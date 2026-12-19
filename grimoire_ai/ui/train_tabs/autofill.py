"""Auto-fill heuristics: derive step-dependent fields and suggest model size / step counts."""

import gradio as gr


def _derive_pt_step_params(steps: int):
    """Auto-fill warmup, log, save, and eval_every from total pre-train steps."""
    steps = max(1, int(steps or 1))
    warmup    = max(1, round(steps * 0.05))
    log_every = max(1, round(steps * 0.005))
    save      = max(1, round(steps * 0.10))
    return (
        gr.update(value=warmup),
        gr.update(value=log_every),
        gr.update(value=save),
        gr.update(value=save),
    )


def _derive_ft_step_params(steps: int):
    """Auto-fill warmup, log, save, and eval_every from total fine-tune steps."""
    steps = max(1, int(steps or 1))
    warmup    = max(1, round(steps * 0.02))
    log_every = max(1, round(steps * 0.05))
    save      = max(1, round(steps * 0.20))
    return (
        gr.update(value=warmup),
        gr.update(value=log_every),
        gr.update(value=save),
        gr.update(value=save),
    )


# Approximate parameter counts for each named preset (used for Chinchilla math).
_PRESET_PARAMS: dict[str, int] = {
    "small-25M":  25_000_000,
    "medium-85M": 85_000_000,
    "large-250M": 250_000_000,
}


def _suggest_preset_from_corpus(corpus_path: str, pt_batch: int, pt_accum: int):
    """Suggest a model size preset and Chinchilla-optimal step count from a corpus binary.

    Reads the token count from the binary's file size (int32 = 4 bytes each),
    then applies the thresholds from docs/history/PARAM_OPT.md Phase 5:
      < 100 M tokens  → small-25M
      100 M–500 M     → medium-85M
      > 500 M         → large-250M

    Also derives pt_steps = round(20 × n_params / (batch × accum × 1024)).

    Returns updates for: pt_preset, pt_d_model, pt_n_layers, pt_n_heads,
    pt_n_kv_heads, pt_d_ff, pt_steps, pt_warmup, pt_log, pt_save, pt_eval_every.
    """
    from pathlib import Path as _Path
    from grimoire_ai.llm.model.config import MODEL_PRESETS

    _no_update = [gr.update()] * 11

    corpus_path = (corpus_path or "").strip()
    if not corpus_path:
        return _no_update

    p = _Path(corpus_path)
    if not p.is_file():
        return _no_update

    try:
        n_tokens = p.stat().st_size // 4  # int32 tokens
    except OSError:
        return _no_update

    if n_tokens < 100_000_000:
        preset = "small-25M"
    elif n_tokens < 500_000_000:
        preset = "medium-85M"
    else:
        preset = "large-250M"

    cfg = MODEL_PRESETS[preset]
    n_params = _PRESET_PARAMS[preset]

    batch = max(int(pt_batch or 1), 1)
    accum = max(int(pt_accum or 1), 1)
    tokens_per_step = batch * accum * 1024  # max_seq_len default
    optimal_steps = round(20 * n_params / tokens_per_step)

    # Compute step-derived fields directly rather than relying on pt_steps.change
    # cascading from a programmatic update, which Gradio does not guarantee.
    step_updates = _derive_pt_step_params(optimal_steps)

    return [
        gr.update(value=preset),
        gr.update(value=cfg.d_model),
        gr.update(value=cfg.n_layers),
        gr.update(value=cfg.n_heads),
        gr.update(value=cfg.n_kv_heads),
        gr.update(value=cfg.d_ff),
        gr.update(value=optimal_steps),
        *step_updates,
    ]


# Target epochs over the fine-tune dataset, tiered by example count. Chinchilla's
# 20-tokens-per-parameter ratio governs pre-training a model from scratch and
# doesn't transfer to fine-tuning an already-trained checkpoint — there, the
# binding constraint is overfitting a small example set (as few as a dozen
# examples), not undertraining, so step count is derived from epochs over the
# dataset instead. Smaller datasets get fewer epochs to limit memorisation.
# Tuned down from an earlier, more generous set of tiers after a 133-example
# run still overfit at 8 epochs: val loss plateaued around step 40 of 66
# while train loss kept falling, the classic overfitting signature.
_FT_EPOCH_TIERS: tuple[tuple[int, int], ...] = (
    (20, 2),
    (100, 3),
    (500, 4),
)
_FT_EPOCHS_DEFAULT = 6

# LoRA only updates the adapter's ~0.5% of parameters with the base frozen,
# so it carries much less overfitting risk than full fine-tuning — that's
# the whole point of the design (see docs/history/PLAN.md). A 111-example LoRA run
# at the full-fine-tune tiers (4 epochs, 28 steps) showed flat, noisy loss
# with no learning trend, i.e. underfitting, not overfitting. LoRA gets
# roughly double the epochs of the full fine-tune tiers.
#
# CAVEAT (eval suite, 111-example saga.jsonl run): this tier's own
# suggestion (8 epochs -> 56 steps) was later found to regress perplexity,
# retrieval hit-rate, and quiz pass-rate well below the base checkpoint,
# while a 12-step run on the same data (the tier the calc would pick for
# ~31 examples) evaluated roughly on par with base. So for this dataset
# size the assumption that doubled epochs stays safely underfitting-biased
# did not hold — the actual overfitting onset lies somewhere between 12
# and 56 steps. Treat these tiers as a starting point, not a guarantee;
# eval before trusting a checkpoint produced from this suggestion.
_FT_LORA_EPOCH_TIERS: tuple[tuple[int, int], ...] = (
    (20, 4),
    (100, 6),
    (500, 8),
)
_FT_LORA_EPOCHS_DEFAULT = 12


def _suggest_ft_steps_from_data(data_path: str, ft_batch: int, ft_accum: int, ft_mode: str):
    """Suggest a total fine-tune step count from the dataset's example count.

    Counts non-empty lines in the JSONL dataset and targets a number of
    epochs that shrinks for smaller datasets, to avoid the overfitting seen
    when running hundreds of steps over a handful of examples. LoRA adapter
    runs use a separate, more generous set of tiers since freezing the base
    weights makes overfitting far less likely than with full fine-tuning.

    Returns updates for: ft_steps, ft_warmup, ft_log, ft_save, ft_eval_every.
    """
    from pathlib import Path as _Path

    _no_update = [gr.update()] * 5

    data_path = (data_path or "").strip()
    if not data_path:
        return _no_update

    p = _Path(data_path)
    if not p.is_file():
        return _no_update

    try:
        n_examples = sum(1 for line in p.read_text(encoding="utf-8").splitlines() if line.strip())
    except OSError:
        return _no_update

    if n_examples == 0:
        return _no_update

    is_agent = ft_mode == "Agent (LoRA adapter)"
    tiers = _FT_LORA_EPOCH_TIERS if is_agent else _FT_EPOCH_TIERS
    epochs = _FT_LORA_EPOCHS_DEFAULT if is_agent else _FT_EPOCHS_DEFAULT
    for threshold, tier_epochs in tiers:
        if n_examples <= threshold:
            epochs = tier_epochs
            break

    batch = max(int(ft_batch or 1), 1)
    accum = max(int(ft_accum or 1), 1)
    effective_batch = batch * accum
    steps = max(10, round(epochs * n_examples / effective_batch))

    # Compute step-derived fields directly rather than relying on ft_steps.change
    # cascading from a programmatic update, which Gradio does not guarantee.
    step_updates = _derive_ft_step_params(steps)

    return [gr.update(value=steps), *step_updates]
