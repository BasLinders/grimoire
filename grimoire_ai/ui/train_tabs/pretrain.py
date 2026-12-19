"""Pre-train tab: launch a pre-training run on a tokenised corpus binary."""

import threading
from pathlib import Path
from typing import Generator, Optional

import gradio as gr

from grimoire_ai.ui.shared import _scan_files
from grimoire_ai.ui.train_tabs.autofill import _derive_pt_step_params, _suggest_preset_from_corpus
from grimoire_ai.ui.train_tabs.streaming import _signal_stop, _stream_training, _wrap_with_buttons


def _refresh_ckpts_pretrain():
    return gr.update(choices=_scan_files("checkpoints/pretrain/", "*.pt"))


def apply_model_preset(preset_name: str):
    """Return field updates for the architectural param fields."""
    from grimoire_ai.llm.model.config import MODEL_PRESETS
    cfg = MODEL_PRESETS.get(preset_name)
    if cfg is None:
        return [gr.update()] * 5
    return [
        gr.update(value=cfg.d_model),
        gr.update(value=cfg.n_layers),
        gr.update(value=cfg.n_heads),
        gr.update(value=cfg.n_kv_heads),
        gr.update(value=cfg.d_ff),
    ]


def run_pretrain(
    corpus_path: str,
    checkpoint_dir: str,
    resume_from: str,
    total_steps: int,
    warmup_steps: int,
    peak_lr: float,
    batch_size: int,
    accumulate_steps: int,
    log_every: int,
    save_every: int,
    val_split: float,
    eval_every: int,
    eval_batches: int,
    d_model: int,
    n_layers: int,
    n_heads: int,
    n_kv_heads: int,
    d_ff: int,
    gradient_checkpointing: bool = False,
    compile_mode: str = "default",
    sample_weights_path: str = "",
    val_stratified: bool = False,
    attention_type: str = "gqa",
    mla_kv_latent_dim: float = 0,
    mla_rope_head_dim: float = 0,
) -> Generator[str, None, None]:
    """Launch a pre-training run and stream log output.

    When ``val_split`` is greater than 0, that fraction of the corpus is held
    out as a validation set -- scattered across many small blocks rather than
    one contiguous tail (see ``train.py``'s ``_split_blocks``), so the held-
    out set is a representative sample rather than whatever happens to sort
    last -- and a validation loss is logged every ``eval_every`` steps
    (averaged over at most ``eval_batches`` batches).  ``val_split = 0``
    disables evaluation and the run behaves exactly as before.

    ``val_stratified``, when ``True`` (and ``val_split > 0``), holds out
    ``val_split`` fraction *within each --weight-pattern tier separately*
    (see ``train.py``'s ``_split_by_tier``) instead of scattering blocks
    corpus-wide -- guarantees every weight tier is represented in
    validation proportional to its own size, so a thin tier can't end up
    with zero validation windows purely by chance. Requires the corpus to
    have been tagged with ``--weight-pattern``; errors if the tag sidecars
    are missing.

    ``sample_weights_path``, when set, points at a ``.npy`` file (built by
    the "Build sample weights" button, or ``scripts/finetune/score_difficulty.py``)
    with one weight per training window — used to build a
    ``WeightedRandomSampler`` instead of uniform shuffling. Left blank,
    training behaves exactly as before.

    ``attention_type`` selects between ``GroupedQueryAttention`` ("gqa",
    default) and the experimental ``MultiHeadLatentAttention`` ("mla") —
    see ``docs/history/architecture_optimization.md`` item #1. ``mla_kv_latent_dim``
    and ``mla_rope_head_dim`` only apply when ``attention_type="mla"``;
    ``0`` means "let the module pick its own default" (``2 * head_dim`` and
    ``head_dim // 2`` respectively), matching this UI's existing "0 = auto"
    convention (e.g. ``eval_batches``).
    """
    import numpy as np
    from grimoire_ai.llm.device import select_device
    from grimoire_ai.llm.model.config import TransformerConfig
    from grimoire_ai.llm.model.transformer import GrimoireTransformer
    from grimoire_ai.llm.training.train import _build_datasets
    from grimoire_ai.llm.training.trainer import Trainer

    stop_event = threading.Event()
    resume = resume_from.strip() or None

    def _train(on_log, on_save, on_done, on_eval):
        device = select_device()
        model_config = TransformerConfig(
            d_model=int(d_model),
            n_layers=int(n_layers),
            n_heads=int(n_heads),
            n_kv_heads=int(n_kv_heads),
            d_ff=int(d_ff),
            attention_type=attention_type,
            mla_kv_latent_dim=_mla_dim_or_none(mla_kv_latent_dim),
            mla_rope_head_dim=_mla_dim_or_none(mla_rope_head_dim),
        )
        model = GrimoireTransformer(model_config)
        train_dataset, val_dataset = _build_datasets(
            corpus_path=corpus_path,
            val_corpus_path=None,
            val_split=float(val_split),
            seq_len=model_config.max_seq_len,
            val_stratified=val_stratified,
        )
        sample_weights = None
        swp = sample_weights_path.strip()
        if swp:
            sample_weights = np.load(swp)
        Trainer(
            model=model,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            total_steps=total_steps,
            warmup_steps=warmup_steps,
            peak_lr=peak_lr,
            batch_size=batch_size,
            accumulate_steps=accumulate_steps,
            log_every=log_every,
            save_every=save_every,
            eval_every=int(eval_every),
            eval_batches=int(eval_batches),
            checkpoint_dir=checkpoint_dir,
            device=device,
            gradient_checkpointing=gradient_checkpointing,
            compile_mode=compile_mode,
            sample_weights=sample_weights,
            on_log=on_log,
            on_save=on_save,
            on_done=on_done,
            on_eval=on_eval,
            stop_event=stop_event,
        ).train(resume_from=resume)

    yield from _wrap_with_buttons(_stream_training(_train, stop_key="pretrain", stop_event=stop_event))


def run_build_sample_weights(
    corpus_path: str,
    val_split: float,
    d_model: int,
    n_layers: int,
    n_heads: int,
    n_kv_heads: int,
    d_ff: int,
    output_path: str,
    val_stratified: bool = False,
) -> str:
    """Build a per-window sample_weights.npy aligned to the exact train region.

    Reuses ``_build_datasets`` — the same function ``run_pretrain`` calls —
    so the resulting weights array is guaranteed to match the training
    dataset's window count and order even when a validation split is set
    (which excludes a scatter of validation blocks from the train region;
    see ``train.py``'s ``_split_blocks``, or ``_split_by_tier`` when
    ``val_stratified`` is set — must match whatever ``run_pretrain`` will
    actually use).
    """
    from grimoire_ai.llm.model.config import TransformerConfig
    from grimoire_ai.llm.training.train import _build_datasets
    from grimoire_ai.llm.data.sample_weights import (
        compute_window_weights,
        load_doc_weight_sidecars,
    )
    import numpy as np

    corpus_path = corpus_path.strip()
    output_path = output_path.strip()
    if not corpus_path:
        return "Error: set a corpus path first."
    if not output_path:
        return "Error: set a sample weights output path first."

    try:
        doc_end_offsets, doc_weights = load_doc_weight_sidecars(corpus_path)
    except FileNotFoundError as exc:
        return f"Error: {exc}"

    model_config = TransformerConfig(
        d_model=int(d_model), n_layers=int(n_layers), n_heads=int(n_heads),
        n_kv_heads=int(n_kv_heads), d_ff=int(d_ff),
    )
    try:
        train_dataset, _ = _build_datasets(
            corpus_path=corpus_path,
            val_corpus_path=None,
            val_split=float(val_split),
            seq_len=model_config.max_seq_len,
            val_stratified=bool(val_stratified),
        )
    except (FileNotFoundError, ValueError) as exc:
        return f"Error: {exc}"

    try:
        window_weights = compute_window_weights(train_dataset.offsets, doc_end_offsets, doc_weights)
    except ValueError as exc:
        return f"Error: {exc}"

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(out_p), window_weights)

    unique, counts = np.unique(window_weights, return_counts=True)
    breakdown = "\n".join(
        f"  weight {w:.2f} -> {c:,} windows ({100 * c / len(window_weights):.1f}%)"
        for w, c in sorted(zip(unique.tolist(), counts.tolist()))
    )
    return (
        f"Wrote {len(window_weights):,} window weights to {out_p}\n"
        f"(train region: {len(train_dataset):,} windows, "
        f"val_split={val_split})\n{breakdown}"
    )


def stop_pretrain() -> None:
    """Signal all running pre-training loops to stop after their current step."""
    _signal_stop("pretrain")


def _toggle_mla_fields(attention_type: str):
    """Show the MLA-specific latent/rope dimension fields only when selected."""
    return gr.update(visible=attention_type == "mla")


def _mla_dim_or_none(value: float) -> Optional[int]:
    """Convert an MLA dimension field's 0-means-auto sentinel to None.

    Mirrors this app's existing "0 = use the built-in default" convention
    (e.g. ``eval_batches``) for ``TransformerConfig``'s optional
    ``mla_kv_latent_dim`` / ``mla_rope_head_dim`` fields, which themselves
    treat ``None`` as "compute a sensible default from head_dim".
    """
    return int(value) or None


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------


def build_pretrain_tab(app: gr.Blocks, dp: dict, ckpts_pretrain: list[str]) -> None:
    """Build the Pre-train tab; ``app`` is needed for its on-load corpus suggestion."""
    with gr.Tab("Pre-train") as pretrain_tab:
        gr.Markdown("Launch a pre-training run on a tokenised corpus binary.")
        with gr.Row():
            pt_corpus = gr.Textbox(
                label="Corpus path (.bin)",
                value="data/processed/corpus.bin",
            )
            pt_ckpt_dir = gr.Textbox(
                label="Checkpoint directory",
                value="checkpoints/pretrain/",
            )
        pt_resume = gr.Dropdown(
            choices=ckpts_pretrain,
            value="",
            label="Resume from checkpoint (.pt)",
            allow_custom_value=True,
            info="Continue a stopped run. Total steps is the final target — resuming from step 5 000 with 10 000 total runs only 5 000 more. Leave blank to start from scratch.",
        )
        with gr.Row():
            pt_steps  = gr.Number(
                label="Total steps", value=10_000, precision=0,
                info="Total training iterations. More = better quality, but slower.",
            )
            pt_warmup = gr.Number(
                label="Warmup steps", value=500, precision=0,
                info="Ramps the learning rate up gradually at the start to avoid unstable early updates. ~5% of Total steps is a safe default.",
            )
            pt_lr = gr.Number(
                label="Peak LR", value=3e-4,
                info="Peak learning rate (how large each weight update is). 3e-4 is well-tested for this model; lower = more stable but slower.",
            )
        with gr.Row():
            pt_batch = gr.Number(
                label="Batch size", value=dp["pt_batch"], precision=0,
                info="Sequences processed per step. Reduce to 1–2 if you run out of memory.",
            )
            pt_accum = gr.Number(
                label="Gradient accum.", value=dp["pt_accum"], precision=0,
                info="Simulates a larger batch without extra memory. Effective batch = Batch size × this value.",
            )
            pt_log = gr.Number(
                label="Log every N steps", value=50, precision=0,
            )
            pt_save = gr.Number(
                label="Save every N steps", value=1000, precision=0,
                info="How often a snapshot is written to disk. More checkpoints = more recovery points but more disk space.",
            )

        # ---- Validation -------------------------------------------------
        with gr.Row():
            pt_val_split = gr.Number(
                label="Validation split", value=0.0,
                info="Fraction of the corpus held out for validation (e.g. 0.01 = 1%), scattered across many blocks rather than one contiguous chunk. 0 disables eval. Train and val share no text.",
            )
            pt_eval_every = gr.Number(
                label="Eval every N steps", value=1000, precision=0,
                info="How often to compute validation loss. Watch train vs val: both falling = healthy; val flattening/rising while train falls = overfitting.",
            )
            pt_eval_batches = gr.Number(
                label="Eval batches", value=50, precision=0,
                info="Max validation batches averaged per eval pass. 0 uses the whole held-out set; a small cap keeps eval fast.",
            )
        pt_val_stratified = gr.Checkbox(
            label="Stratify validation by weight tags", value=False,
            info="Hold out Validation split's fraction within each --weight-pattern tier separately, "
                 "instead of scattering blocks corpus-wide. Guarantees every tier (e.g. official-book "
                 "content) gets validation windows proportional to its own size, rather than a thin "
                 "tier possibly getting zero by chance. Requires the corpus to have been tagged with "
                 "--weight-pattern in the Preprocess tab; errors otherwise.",
        )

        # ---- Memory options -----------------------------------------
        with gr.Row():
            pt_grad_ckpt = gr.Checkbox(
                label="Gradient checkpointing",
                value=dp["grad_ckpt"],
                info="Recompute block activations during backward instead of storing them. "
                     "Halves peak VRAM at a cost of ~20 % slower training. "
                     "Recommended for medium-85M / large-250M on GPUs with < 16 GB VRAM.",
            )

        # ---- Compile options ------------------------------------------
        with gr.Row():
            pt_compile_mode = gr.Dropdown(
                choices=["default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"],
                value="default",
                label="torch.compile mode",
                info="CUDA only, no effect on CPU/MPS. 'max-autotune' spends much "
                     "longer autotuning kernels per shape in exchange for faster "
                     "steady-state steps -- worth it for pretraining's thousands of "
                     "steps at one fixed shape, but the actual crossover point "
                     "depends on your GPU. Not switched by default: A/B it against "
                     "'default' on your own hardware first (see "
                     "docs/history/speed_optimization.md item #3).",
            )

        # ---- Model architecture -------------------------------------
        with gr.Accordion("Model architecture", open=False):
            gr.Markdown(
                "Choose a preset or adjust individual dimensions. "
                "**Changing these requires training from scratch** — "
                "you cannot resume a run with a different architecture."
            )
            pt_preset = gr.Dropdown(
                choices=["small-25M", "medium-85M", "large-250M"],
                value="small-25M",
                label="Size preset",
                info="small-25M: fast, good for small corpora. medium-85M: recommended once corpus exceeds 100M tokens. large-250M: requires 8 GB+ VRAM.",
            )
            with gr.Row():
                pt_d_model   = gr.Number(label="d_model",   value=512,  precision=0, info="Embedding dimension. Larger = more expressive but slower.")
                pt_n_layers  = gr.Number(label="n_layers",  value=6,    precision=0, info="Number of transformer blocks stacked.")
                pt_n_heads   = gr.Number(label="n_heads",   value=8,    precision=0, info="Number of attention heads. Must divide d_model evenly.")
                pt_n_kv_heads= gr.Number(label="n_kv_heads",value=2,    precision=0, info="Key/value heads for grouped query attention. Must divide n_heads evenly.")
                pt_d_ff      = gr.Number(label="d_ff",      value=1408, precision=0, info="Feed-forward hidden dimension. Default ≈ 2/3 × 4 × d_model.")

            pt_preset.change(
                fn=apply_model_preset,
                inputs=[pt_preset],
                outputs=[pt_d_model, pt_n_layers, pt_n_heads, pt_n_kv_heads, pt_d_ff],
            )

            pt_attention_type = gr.Dropdown(
                choices=["gqa", "mla"],
                value="gqa",
                label="Attention type",
                info="gqa: shipped default, used by every existing checkpoint. "
                     "mla (Multi-Head Latent Attention, experimental — "
                     "docs/history/architecture_optimization.md item #1): compresses "
                     "K/V into a shared low-rank latent instead of per-head "
                     "caching, aiming for a smaller KV cache. Not yet "
                     "validated by a real training run — compare against a "
                     "gqa run before trusting it for production.",
            )
            with gr.Row(visible=False) as pt_mla_row:
                pt_mla_kv_latent_dim = gr.Number(
                    label="MLA kv_latent_dim", value=0, precision=0,
                    info="Compressed K/V bottleneck dimension (mla only). 0 = auto (2 × head_dim).",
                )
                pt_mla_rope_head_dim = gr.Number(
                    label="MLA rope_head_dim", value=0, precision=0,
                    info="Decoupled RoPE channel dimension per head (mla only). Must be even. 0 = auto (head_dim // 2).",
                )
            pt_attention_type.change(
                fn=_toggle_mla_fields,
                inputs=[pt_attention_type],
                outputs=[pt_mla_row],
            )

        _pt_corpus_outputs = [
            pt_preset, pt_d_model, pt_n_layers, pt_n_heads, pt_n_kv_heads, pt_d_ff,
            pt_steps, pt_warmup, pt_log, pt_save, pt_eval_every,
        ]
        pt_corpus.change(
            fn=_suggest_preset_from_corpus,
            inputs=[pt_corpus, pt_batch, pt_accum],
            outputs=_pt_corpus_outputs,
        )
        app.load(
            fn=_suggest_preset_from_corpus,
            inputs=[pt_corpus, pt_batch, pt_accum],
            outputs=_pt_corpus_outputs,
        )

        pt_steps.change(
            fn=_derive_pt_step_params,
            inputs=[pt_steps],
            outputs=[pt_warmup, pt_log, pt_save, pt_eval_every],
        )

        # ---- Sample weighting -----------------------------------------
        with gr.Accordion("Sample weighting (optional)", open=False):
            gr.Markdown(
                "If you tagged files with `--weight-pattern` in the "
                "Preprocess tab, build a per-window weights file here — "
                "training then uses a `WeightedRandomSampler` to see "
                "high-weight windows more often, instead of uniform "
                "shuffling. Also accepts a difficulty-weights file from "
                "`scripts/finetune/score_difficulty.py`. Leave the path blank to "
                "train unweighted, as before."
            )
            pt_sample_weights = gr.Textbox(
                label="Sample weights path (.npy)",
                value="",
                placeholder="data/processed/source_weights.npy",
                info="Loaded and passed to WeightedRandomSampler if set; ignored if blank.",
            )
            pt_build_weights_btn = gr.Button("Build sample weights from tags")
            pt_build_weights_log = gr.Textbox(
                label="Build weights result", lines=4, interactive=False,
            )
            pt_build_weights_btn.click(
                fn=run_build_sample_weights,
                inputs=[
                    pt_corpus, pt_val_split,
                    pt_d_model, pt_n_layers, pt_n_heads, pt_n_kv_heads, pt_d_ff,
                    pt_sample_weights, pt_val_stratified,
                ],
                outputs=[pt_build_weights_log],
            )

        with gr.Row():
            pt_run_btn  = gr.Button("Start pre-training", variant="primary")
            pt_stop_btn = gr.Button(
                "Stop", interactive=False, elem_classes="stop-btn", scale=0, min_width=80
            )
        pt_log_box  = gr.Textbox(
            label="Training log",
            lines=20,
            interactive=False,
            autoscroll=True,
        )
        pt_run_btn.click(
            fn=run_pretrain,
            inputs=[
                pt_corpus, pt_ckpt_dir, pt_resume,
                pt_steps, pt_warmup, pt_lr,
                pt_batch, pt_accum, pt_log, pt_save,
                pt_val_split, pt_eval_every, pt_eval_batches,
                pt_d_model, pt_n_layers, pt_n_heads, pt_n_kv_heads, pt_d_ff,
                pt_grad_ckpt, pt_compile_mode, pt_sample_weights, pt_val_stratified,
                pt_attention_type, pt_mla_kv_latent_dim, pt_mla_rope_head_dim,
            ],
            outputs=[pt_log_box, pt_run_btn, pt_stop_btn],
        )
        # No ``cancels=`` here: Trainer already polls ``stop_event`` and
        # exits its loop gracefully, which lets this generator reach its
        # final cleanup yield and re-enable the Start button. Cancelling
        # the Gradio event outright would kill the generator mid-stream,
        # leaving Start permanently disabled until the app restarts.
        pt_stop_btn.click(fn=stop_pretrain, inputs=[], outputs=[])
        pretrain_tab.select(fn=_refresh_ckpts_pretrain, outputs=[pt_resume])
