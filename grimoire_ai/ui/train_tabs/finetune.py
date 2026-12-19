"""Fine-tune tab: full instruction fine-tune or LoRA agent adapter on a JSONL dataset."""

import threading
from typing import Generator

import gradio as gr

from grimoire_ai.ui.shared import _refresh_ckpts_all, _scan_files
from grimoire_ai.ui.train_tabs.autofill import _derive_ft_step_params, _suggest_ft_steps_from_data
from grimoire_ai.ui.train_tabs.streaming import _signal_stop, _stream_training, _wrap_with_buttons


def _refresh_jsonl_choices():
    return gr.update(choices=_scan_files("data/finetune/", "*.jsonl"))


def read_checkpoint_config(checkpoint_path: str) -> str:
    """Return a human-readable summary of the model config stored in a checkpoint.

    Used by the Fine-tune tab to show the architecture of the checkpoint being
    fine-tuned, so the user knows what model size they are working with.
    """
    path = checkpoint_path.strip() if checkpoint_path else ""
    if not path:
        return ""
    from pathlib import Path as _Path
    if not _Path(path).exists():
        return "Checkpoint not found."
    try:
        import torch as _torch
        ckpt = _torch.load(path, map_location="cpu", weights_only=True)
        cfg = ckpt.get("config", {})
        d_model   = cfg.get("d_model", "?")
        n_layers  = cfg.get("n_layers", "?")
        n_heads   = cfg.get("n_heads", "?")
        n_kv      = cfg.get("n_kv_heads", "?")
        d_ff      = cfg.get("d_ff", "?")
        vocab     = cfg.get("vocab_size", "?")
        max_seq   = cfg.get("max_seq_len", "?")
        step      = ckpt.get("step", "?")
        # Absent in checkpoints saved before attention_type existed — those
        # all predate MLA, so "gqa" is the correct default, not a guess.
        attn_type = cfg.get("attention_type", "gqa")
        # Match to a known preset for a friendly label.
        from grimoire_ai.llm.model.config import MODEL_PRESETS
        label = next(
            (name for name, p in MODEL_PRESETS.items()
             if p.d_model == d_model and p.n_layers == n_layers),
            "custom",
        )
        return (
            f"Architecture: {label}  |  "
            f"d_model={d_model}  n_layers={n_layers}  n_heads={n_heads}  "
            f"n_kv_heads={n_kv}  d_ff={d_ff}  attention={attn_type}  "
            f"vocab={vocab}  max_seq={max_seq}  |  "
            f"saved at step {step}"
        )
    except Exception as exc:
        return f"Could not read checkpoint: {exc}"


def run_finetune(
    pretrain_ckpt: str,
    resume_from: str,
    data_path: str,
    vocab_path: str,
    checkpoint_dir: str,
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
    early_stop_enabled: bool = True,
    early_stop_patience: int = 2,
    max_seq_len: int = 512,
    lora_rank: int = 0,
    lora_alpha: float = 16.0,
    lora_targets: str = "q_proj,v_proj",
    agent_name: str = "",
) -> Generator[str, None, None]:
    """Launch a fine-tuning run and stream log output.

    When ``val_split`` is greater than 0, that fraction of the examples is
    randomly held out (seeded, no leakage) and a validation loss is logged
    every ``eval_every`` steps.  ``val_split = 0`` disables evaluation.

    When ``early_stop_enabled`` is set, training stops once validation loss
    fails to improve beyond bootstrap sampling noise for ``early_stop_patience``
    consecutive evals, instead of always running the full ``total_steps`` —
    this removes the need to hand-pick a step count from epoch math. It
    requires a validation set; if ``val_split`` is 0 a 10% split is used
    automatically so early stopping has data to act on.
    """
    from grimoire_ai.llm.data.conversation import ConversationDataset
    from grimoire_ai.llm.device import select_device
    from grimoire_ai.llm.model.config import TransformerConfig
    from grimoire_ai.llm.model.transformer import GrimoireTransformer
    from grimoire_ai.llm.tokenizer.bpe import BytePairEncoder
    from grimoire_ai.llm.training.checkpoint import load_checkpoint
    from grimoire_ai.llm.training.finetune import split_dataset
    from grimoire_ai.llm.training.trainer import Trainer

    stop_event = threading.Event()
    resume = resume_from.strip() or None
    pretrain_ckpt = (pretrain_ckpt or "").strip()
    data_path = (data_path or "").strip()

    _btn_idle = (gr.update(interactive=True), gr.update(interactive=False))
    if not pretrain_ckpt:
        yield "Error: No pre-trained checkpoint selected.", *_btn_idle
        return
    if not data_path:
        yield "Error: No fine-tune data file selected.", *_btn_idle
        return

    def _train(on_log, on_save, on_done, on_eval):
        from pathlib import Path as _Path
        from grimoire_ai.llm.model.lora import save_lora as _save_lora

        device = select_device()
        ckpt = load_checkpoint(pretrain_ckpt)
        config = TransformerConfig.from_dict(ckpt["config"])
        model = GrimoireTransformer(config)
        model.load_state_dict(ckpt["model"])
        tokenizer = BytePairEncoder.load(vocab_path)
        dataset = ConversationDataset(
            path=data_path,
            tokenizer=tokenizer,
            max_seq_len=min(max_seq_len, config.max_seq_len),
        )
        es_enabled = bool(early_stop_enabled)
        es_patience = max(1, int(early_stop_patience or 1))
        effective_val_split = float(val_split)
        if es_enabled and effective_val_split <= 0:
            effective_val_split = 0.1
        train_dataset, val_dataset = split_dataset(dataset, effective_val_split)

        # LoRA: freeze base weights, wrap target layers.
        lora_rank_int = int(lora_rank)
        lora_targets_list = [t.strip() for t in lora_targets.split(",") if t.strip()]
        if lora_rank_int > 0:
            model.add_lora_adapters(
                rank=lora_rank_int, alpha=float(lora_alpha), targets=lora_targets_list
            )

        def _on_save_combined(step: int, elapsed: float) -> None:
            if lora_rank_int > 0:
                lora_path = _Path(checkpoint_dir) / f"step_{step:07d}.lora"
                _save_lora(model, lora_rank_int, float(lora_alpha), lora_targets_list, str(lora_path))
            if on_save is not None:
                on_save(step, elapsed)

        # Capture the actual final step and elapsed time reported by Trainer.on_done
        # so the final-save log entry shows accurate values instead of synthetic ones.
        _done_info: list = []

        def _on_done_capturing(step: int, elapsed: float) -> None:
            _done_info.append((step, elapsed))
            on_done(step, elapsed)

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
            early_stop_enabled=es_enabled,
            early_stop_patience=es_patience,
            checkpoint_dir=checkpoint_dir,
            device=device,
            on_log=on_log,
            on_save=_on_save_combined,
            on_done=_on_done_capturing,
            on_eval=on_eval,
            stop_event=stop_event,
            model_state_dict_fn=model.merged_state_dict if lora_rank_int > 0 else None,
        ).train(resume_from=resume)

        if lora_rank_int > 0 and not stop_event.is_set():
            # Strip any directory separators from the agent name to prevent
            # path traversal (e.g. "../../../tmp/evil" → "evil").
            _raw = (agent_name or "").strip() or "lora_final"
            _safe_name = _Path(_raw).name or "lora_final"
            _final = _Path(checkpoint_dir) / f"{_safe_name}.lora"
            try:
                _save_lora(model, lora_rank_int, float(lora_alpha), lora_targets_list, str(_final))
            except Exception as exc:
                raise RuntimeError(f"Failed to save final LoRA adapter to {_final}: {exc}") from exc
            _step, _elapsed = _done_info[0] if _done_info else (int(total_steps), 0.0)
            on_save(_step, _elapsed)

    yield from _wrap_with_buttons(_stream_training(_train, stop_key="finetune", stop_event=stop_event))


def stop_finetune() -> None:
    """Signal all running fine-tuning loops to stop after their current step."""
    _signal_stop("finetune")


def _toggle_finetune_mode(mode: str):
    """Update defaults when the fine-tune mode dropdown changes."""
    is_agent = mode == "Agent (LoRA adapter)"
    rank = 8 if is_agent else 0
    return (
        gr.update(visible=is_agent, value=""),                                           # ft_agent_name
        gr.update(value=rank),                                                            # ft_lora_rank
        gr.update(value="checkpoints/lora/" if is_agent else "checkpoints/finetune/"),  # ft_ckpt_dir
        gr.update(value=""),                                                              # ft_resume
        gr.update(value=float(rank) if rank > 0 else 16.0),                             # ft_lora_alpha
        # LoRA only updates ~0.5% of parameters, so the same 5e-5 peak LR used
        # for full fine-tuning barely moves the adapter weights in a handful
        # of steps. Use a higher LR for the adapter's much smaller update.
        gr.update(value=2e-4 if is_agent else 5e-5),                                     # ft_lr
    )


def _derive_lora_alpha(rank: int):
    """Keep LoRA alpha equal to rank (gives scale=1); fall back to 16 when rank=0."""
    return gr.update(value=float(rank) if rank > 0 else 16.0)


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------


def build_finetune_tab(dp: dict, ckpts_all: list[str], jsonl_choices: list[str]) -> None:
    """Build the Fine-tune tab inside the enclosing ``gr.Blocks``."""
    with gr.Tab("Fine-tune") as finetune_tab:
        gr.Markdown(
            "Specialise a pre-trained model on a conversation dataset. "
            "Fine-tuning teaches the model to respond in a specific style or domain "
            "without retraining from scratch."
        )
        ft_mode = gr.Dropdown(
            choices=["Base (instruction fine-tune)", "Agent (LoRA adapter)"],
            value="Base (instruction fine-tune)",
            label="Fine-tune mode",
            info=(
                "Base: full fine-tune on general conversation examples — produces the shared "
                "base_chat.pt used by all agents. "
                "Agent: LoRA adapter for domain specialisation — produces a small .lora file "
                "that swaps in at inference time."
            ),
        )
        with gr.Row():
            ft_pretrain_ckpt = gr.Dropdown(
                choices=ckpts_all,
                value="",
                label="Pre-trained checkpoint (.pt)",
                allow_custom_value=True,
                info="The checkpoint fine-tuning builds on — a Pre-train checkpoint for a "
                     "new base fine-tune, or an existing base/fine-tuned checkpoint when "
                     "training a LoRA agent on top of it.",
            )
            ft_ckpt_info = gr.Textbox(
                label="Checkpoint architecture",
                interactive=False,
                info="Architecture and step count read from the checkpoint above.",
            )
        ft_pretrain_ckpt.change(
            fn=read_checkpoint_config,
            inputs=[ft_pretrain_ckpt],
            outputs=[ft_ckpt_info],
        )
        with gr.Row():
            ft_data = gr.Dropdown(
                choices=jsonl_choices,
                value="",
                label="JSONL dataset path",
                allow_custom_value=True,
                info='Each line must be a JSON object with "prompt" and "response" keys.',
            )
            ft_vocab = gr.Textbox(
                label="Vocabulary path (.json)",
                value="data/tokenizer/bpe.json",
                info="Must be the same vocabulary used during pre-training — mismatching produces garbled output.",
            )
        with gr.Row():
            ft_ckpt_dir = gr.Textbox(
                label="Output checkpoint directory",
                value="checkpoints/finetune/",
            )
            ft_max_seq = gr.Number(
                label="Max sequence length", value=512, precision=0,
                info="Max tokens per prompt+response pair. Pairs longer than this are truncated. Longer = more memory.",
            )
        ft_resume = gr.Dropdown(
            choices=ckpts_all,
            value="",
            label="Resume fine-tune from checkpoint (.pt)",
            allow_custom_value=True,
            info="Continue a stopped fine-tuning run. Restores optimizer state and step counter. Leave blank to start from scratch.",
        )
        with gr.Row():
            ft_steps  = gr.Number(
                label="Total steps", value=500, precision=0,
                info="Fine-tuning needs far fewer steps than pre-training. Too many can make the model forget its general knowledge.",
            )
            ft_warmup = gr.Number(
                label="Warmup steps", value=10, precision=0,
                info="Ramps the learning rate up gradually to avoid disruptive early updates. ~2% of Total steps is a safe default.",
            )
            ft_lr = gr.Number(
                label="Peak LR", value=5e-5,
                info="Keep this much lower than pre-training (5e-5 vs 3e-4) to make careful adjustments without overwriting prior learning.",
            )
        with gr.Row():
            ft_batch = gr.Number(
                label="Batch size", value=dp["ft_batch"], precision=0,
                info="Examples processed per step. Reduce to 1–2 if you run out of memory.",
            )
            ft_accum = gr.Number(
                label="Gradient accum.", value=dp["ft_accum"], precision=0,
                info="Simulates a larger batch without extra memory. Effective batch = Batch size × this value.",
            )
            ft_log = gr.Number(
                label="Log every N steps", value=25, precision=0,
            )
            ft_save = gr.Number(
                label="Save every N steps", value=100, precision=0,
                info="How often a snapshot is written to disk. More checkpoints = more recovery points but more disk space.",
            )
        with gr.Row():
            ft_val_split = gr.Number(
                label="Validation split", value=0.0,
                info="Fraction of examples randomly held out for validation (e.g. 0.1 = 10%). 0 disables eval. Fine-tune sets are small, so watch for val loss rising — the classic sign of over-fitting.",
            )
            ft_eval_every = gr.Number(
                label="Eval every N steps", value=100, precision=0,
                info="How often to compute validation loss on the held-out examples. Watch train vs val: both falling = healthy; val flattening/rising while train falls = overfitting.",
            )
            ft_eval_batches = gr.Number(
                label="Eval batches", value=0, precision=0,
                info="Max validation batches averaged per eval pass. 0 uses the whole held-out set (recommended for small fine-tune sets).",
            )
        with gr.Row():
            ft_early_stop = gr.Checkbox(
                label="Auto-stop on validation plateau", value=True,
                info=(
                    "Stops once validation loss stops improving beyond bootstrap "
                    "sampling noise for N consecutive evals — removes the need to "
                    "hand-pick a total step count. Falls back to a 10% validation "
                    "split automatically if 'Validation split' above is 0."
                ),
            )
            ft_early_stop_patience = gr.Number(
                label="Patience (evals)", value=2, precision=0,
                info="Consecutive non-improving evals tolerated before stopping.",
            )
        ft_agent_name = gr.Textbox(
            label="Agent name",
            placeholder="saga",
            info="Names the final output file: <name>.lora in the checkpoint directory. Leave blank for 'lora_final'.",
            visible=False,
        )
        with gr.Accordion("LoRA (parameter-efficient fine-tuning)", open=False):
            gr.Markdown(
                "LoRA freezes the base weights and trains only two small matrices "
                "per adapted layer (~0.5% of parameters). Each persona becomes a "
                "2–5 MB `.lora` file instead of a full checkpoint copy. "
                "Set **LoRA rank** to 0 to use standard full fine-tuning."
            )
            with gr.Row():
                ft_lora_rank = gr.Slider(
                    minimum=0, maximum=64, step=1, value=0,
                    label="LoRA rank (0 = full fine-tune)",
                    info="Higher rank = more capacity but more parameters. Typical: 8 or 16.",
                )
                ft_lora_alpha = gr.Number(
                    value=16.0, label="LoRA alpha",
                    info="Effective scale = alpha / rank. Set equal to rank for scale=1.",
                )
                ft_lora_targets = gr.Textbox(
                    value="q_proj,v_proj",
                    label="LoRA targets (comma-separated)",
                    info=(
                        "Linear layers to adapt. Attention: q_proj, k_proj, v_proj, o_proj. "
                        "FFN: gate_proj, up_proj, down_proj."
                    ),
                )
        with gr.Row():
            ft_run_btn  = gr.Button("Start fine-tuning", variant="primary")
            ft_stop_btn = gr.Button(
                "Stop", interactive=False, elem_classes="stop-btn", scale=0, min_width=80
            )
        ft_log_box  = gr.Textbox(
            label="Training log",
            lines=20,
            interactive=False,
            autoscroll=True,
        )
        ft_mode.change(
            fn=_toggle_finetune_mode,
            inputs=[ft_mode],
            outputs=[ft_agent_name, ft_lora_rank, ft_ckpt_dir, ft_resume, ft_lora_alpha, ft_lr],
        )
        ft_steps.change(
            fn=_derive_ft_step_params,
            inputs=[ft_steps],
            outputs=[ft_warmup, ft_log, ft_save, ft_eval_every],
        )
        _ft_data_outputs = [ft_steps, ft_warmup, ft_log, ft_save, ft_eval_every]
        ft_data.change(
            fn=_suggest_ft_steps_from_data,
            inputs=[ft_data, ft_batch, ft_accum, ft_mode],
            outputs=_ft_data_outputs,
        )
        ft_mode.change(
            fn=_suggest_ft_steps_from_data,
            inputs=[ft_data, ft_batch, ft_accum, ft_mode],
            outputs=_ft_data_outputs,
        )
        ft_lora_rank.change(
            fn=_derive_lora_alpha,
            inputs=[ft_lora_rank],
            outputs=[ft_lora_alpha],
        )
        ft_run_btn.click(
            fn=run_finetune,
            inputs=[
                ft_pretrain_ckpt, ft_resume, ft_data, ft_vocab, ft_ckpt_dir,
                ft_steps, ft_warmup, ft_lr,
                ft_batch, ft_accum, ft_log, ft_save,
                ft_val_split, ft_eval_every, ft_eval_batches,
                ft_early_stop, ft_early_stop_patience,
                ft_max_seq,
                ft_lora_rank, ft_lora_alpha, ft_lora_targets,
                ft_agent_name,
            ],
            outputs=[ft_log_box, ft_run_btn, ft_stop_btn],
        )
        # See the pretrain tab's stop button wiring for why ``cancels=``
        # is intentionally omitted: Trainer's stop_event polling already
        # lets this generator shut down gracefully and re-enable Start.
        ft_stop_btn.click(fn=stop_finetune, inputs=[], outputs=[])
        finetune_tab.select(fn=_refresh_ckpts_all, outputs=[ft_pretrain_ckpt])
        finetune_tab.select(fn=_refresh_jsonl_choices, outputs=[ft_data])
        finetune_tab.select(fn=_refresh_ckpts_all, outputs=[ft_resume])
