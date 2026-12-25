"""Grimoire training/eval UI.

A seven-tab Gradio web app for managing the full Grimoire training and
evaluation workflow without touching the CLI. Chat lives in a separate app
(``grimoire_ai.ui.chat_app``) — see that module's docstring for why.

Tabs
----
Preprocess
    Train a BPE tokenizer on raw .txt files and write a binary corpus for
    pre-training.  Run this once before the Pre-train tab.

Pre-train
    Launch a pre-training run on a tokenized corpus binary.  Hyperparameters
    mirror the defaults in ``grimoire.llm.training.train``.  Loss is streamed
    live via the ``Trainer.on_log`` callback — no stdout polling.

Fine-tune
    Continue from a pre-trained checkpoint on a JSONL conversation dataset.
    Hyperparameters mirror ``grimoire.llm.training.finetune``.

Scale
    Chinchilla scaling-law calculator for choosing model size vs. corpus size.

Evaluate
    Run the evaluation harness (perplexity/BPC, retrieval hit-rate, Q&A quiz)
    against a checkpoint and write timestamped results to ``data/eval/``.

Ingest
    Scrape and convert content into corpus ``.txt`` files.  Supports web
    URLs, PDF, DOCX, Markdown, plain text, and images (OCR).  Three cleaning
    presets control how aggressively boilerplate is stripped.

Corpus
    Pre-build the semantic embedding index for a corpus directory so the
    chat app loads in seconds instead of re-embedding on every session start.

Usage
-----
    python -m grimoire_ai.ui
    # then open http://localhost:7860
"""

import os

import gradio as gr

from grimoire_ai.ui.shared import (
    _CSS,
    _THEME,
    _detect_device_profile,
    _scan_files,
    _scan_subdirs,
    add_header,
)
from grimoire_ai.ui.train_tabs.corpus import build_corpus_tab
from grimoire_ai.ui.train_tabs.evaluate import build_evaluate_tab
from grimoire_ai.ui.train_tabs.finetune import build_finetune_tab
from grimoire_ai.ui.train_tabs.ingest import build_ingest_tab
from grimoire_ai.ui.train_tabs.preprocess import build_preprocess_tab
from grimoire_ai.ui.train_tabs.pretrain import build_pretrain_tab
from grimoire_ai.ui.train_tabs.scale import build_scale_tab


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------

def build_train_app() -> gr.Blocks:
    """Assemble and return the training/eval Gradio Blocks app.

    Each tab lives in its own ``grimoire_ai.ui.train_tabs`` module. The
    filesystem choice lists below are scanned once at startup so dropdowns
    are populated immediately on load; that snapshot goes stale as soon as a
    run writes a new file, so each tab also re-scans on its ``.select()``
    event to always show what is actually on disk.
    """
    ckpts_all      = _scan_files("checkpoints/", "*.pt", recursive=True)
    ckpts_pretrain = _scan_files("checkpoints/pretrain/", "*.pt")
    corpus_dirs    = _scan_subdirs("data/corpus/")
    jsonl_choices  = _scan_files("data/finetune/", "*.jsonl")

    # Probe compute device once; used to set sensible defaults for memory-sensitive fields.
    dp = _detect_device_profile()

    with gr.Blocks(title="Grimoire") as app:
        add_header()
        build_preprocess_tab()
        build_pretrain_tab(app, dp, ckpts_pretrain)
        build_finetune_tab(dp, ckpts_all, jsonl_choices)
        build_scale_tab(dp, ckpts_all)
        build_evaluate_tab(dp, ckpts_all, corpus_dirs)
        build_ingest_tab()
        build_corpus_tab(ckpts_all, corpus_dirs)

    return app


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def launch_train(
    share: bool = False,
    port: int = 7860,
    inbrowser: bool = True,
    server_name: str = "127.0.0.1",
) -> None:
    """Build and launch the training/eval Gradio app.

    Args:
        share: If ``True``, create a public Gradio tunnel (requires internet).
        port: Local port to serve the app on.
        inbrowser: If ``True`` (default), open the default browser automatically
            when the server is ready.
        server_name: Host to bind to. Defaults to localhost-only; pass
            ``"0.0.0.0"`` to accept connections from outside the local
            machine (e.g. when running inside a Docker container).
    """
    build_train_app().queue().launch(
        server_name=server_name, server_port=port, share=share,
        inbrowser=inbrowser, theme=_THEME, css=_CSS,
    )


def main() -> None:
    """Console-script entry point (``grimoire-ui``).

    Host/port/inbrowser are read from environment variables so the same
    launch logic works unchanged for local development and for
    containerized deployments — locally these env vars are simply unset and
    the defaults below apply.
    """
    inbrowser_env = os.environ.get("GRIMOIRE_UI_INBROWSER", "1").strip().lower()
    launch_train(
        server_name=os.environ.get("GRIMOIRE_UI_HOST", "127.0.0.1"),
        port=int(os.environ.get("GRIMOIRE_UI_PORT", "7860")),
        inbrowser=inbrowser_env not in ("0", "false", "no"),
    )


if __name__ == "__main__":
    main()
