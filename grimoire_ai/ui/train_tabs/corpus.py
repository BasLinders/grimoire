"""Corpus tab: pre-build the semantic embedding index for a corpus directory."""

import json
import threading
from pathlib import Path
from typing import Generator

import gradio as gr

from grimoire_ai.ui.shared import _refresh_ckpts_all, _refresh_corpus_dirs
from grimoire_ai.ui.train_tabs.streaming import _signal_stop, _stream_task, _wrap_with_buttons


def corpus_index_status(corpus_dir: str, checkpoint_path: str) -> str:
    """Return a human-readable summary of the current index state."""
    from grimoire_ai.llm.inference.rag_index import RagIndex
    corpus_dir = corpus_dir.strip()
    checkpoint_path = checkpoint_path.strip()
    if not corpus_dir:
        return "Enter a corpus directory to check status."
    index_dir = Path(corpus_dir) / ".semantic_index"
    if not index_dir.is_dir():
        return "No index found — click Build to create one."
    try:
        meta = json.loads((index_dir / "meta.json").read_text(encoding="utf-8"))
        n = meta.get("n_passages", "?")
        faiss_present = (index_dir / "faiss.index").is_file()
        backend = "FAISS + brute-force fallback" if faiss_present else "brute-force cosine"
        index_info = f"{n} passage(s) indexed  |  backend: {backend}"
    except Exception:
        return "Index present but unreadable — click Build to recreate it."
    if not checkpoint_path:
        return f"Index found  |  {index_info}  |  Enter a checkpoint path to check freshness."
    hashes = RagIndex.compute_source_hashes([corpus_dir], checkpoint_path, cache_dir=index_dir)
    stale = RagIndex.is_stale(index_dir, hashes)
    return f"{'STALE — rebuild needed' if stale else 'Fresh'}  |  {index_info}"


def run_build_index(
    corpus_dir: str,
    checkpoint_path: str,
    vocab_path: str,
) -> Generator[str, None, None]:
    """Pre-compute and persist the semantic index for a corpus directory."""
    from grimoire_ai.llm.inference.engine import InferenceEngine
    from grimoire_ai.llm.inference.rag_index import RagIndex

    corpus_dir = corpus_dir.strip()
    checkpoint_path = checkpoint_path.strip()
    vocab_path = vocab_path.strip()

    stop_event = threading.Event()

    def _task(on_progress):
        p = Path(corpus_dir)
        if not p.is_dir():
            raise ValueError(f"Corpus directory not found: {corpus_dir}")
        if not checkpoint_path:
            raise ValueError("Checkpoint path is required.")
        if not vocab_path:
            raise ValueError("Vocabulary path is required.")

        on_progress("Loading model …")
        engine = InferenceEngine(
            checkpoint_path=checkpoint_path,
            tokenizer_path=vocab_path,
        )
        on_progress(f"Model loaded  ({engine.model.num_parameters():,} params)")

        documents: list[tuple[str, str]] = []
        for txt in sorted(p.glob("*.txt")):
            documents.append((txt.read_text(encoding="utf-8"), txt.stem))
        if not documents:
            raise ValueError(f"No .txt files found in {corpus_dir}")
        on_progress(f"Found {len(documents)} source file(s).  Embedding passages …")

        retriever = engine.build_semantic_corpus(documents, on_progress=on_progress)
        on_progress(f"Indexed {retriever.size} passage(s).  Saving index …")

        index_dir = p / ".semantic_index"
        hashes = RagIndex.compute_source_hashes([corpus_dir], checkpoint_path, cache_dir=index_dir)
        retriever.save_index(index_dir, source_hashes=hashes)

        faiss_built = (index_dir / "faiss.index").is_file()
        backend = "FAISS + brute-force fallback" if faiss_built else "brute-force cosine"
        on_progress(
            f"Index saved to {index_dir}\n"
            f"  Passages: {retriever.size}  |  Backend: {backend}"
        )

    yield from _wrap_with_buttons(_stream_task(_task, stop_key="corpus", stop_event=stop_event))


def stop_build_index() -> None:
    """Signal all running index build tasks to stop."""
    _signal_stop("corpus")


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------


def build_corpus_tab(ckpts_all: list[str], corpus_dirs: list[str]) -> None:
    """Build the Corpus tab inside the enclosing ``gr.Blocks``."""
    with gr.Tab("Corpus") as corpus_tab:
        gr.Markdown(
            "Pre-compute the semantic embedding index for a corpus directory.  "
            "The index is stored as `.semantic_index/` inside the corpus directory "
            "and is reloaded automatically by the chat app whenever the source files "
            "and checkpoint haven't changed.  Run this once after training or after "
            "adding new corpus files — the chat app will load in seconds instead of "
            "re-embedding from scratch on every session start.\n\n"
            "Requires the same checkpoint that will be used in Chat.  Switching "
            "checkpoints automatically invalidates the index (MD5 content hashes are "
            "compared, not file timestamps)."
        )
        with gr.Row():
            ci_corpus_dir = gr.Dropdown(
                choices=corpus_dirs,
                value=corpus_dirs[0] if corpus_dirs else "",
                label="Corpus directory (.txt files)",
                allow_custom_value=True,
                info="Directory of plain-text corpus files.  The index is stored inside it as .semantic_index/.",
            )
            ci_checkpoint = gr.Dropdown(
                choices=ckpts_all,
                value="",
                label="Checkpoint (.pt)",
                allow_custom_value=True,
                info="Model checkpoint used to embed passages.  Must match the checkpoint you will load in Chat.",
            )
        ci_vocab = gr.Textbox(
            label="Vocabulary path (.json)",
            value="data/tokenizer/bpe.json",
            info="BPE vocabulary.  Must match the vocabulary used at training time.",
        )
        ci_status = gr.Textbox(
            label="Index status",
            interactive=False,
            info="Shows whether the current index is fresh or needs a rebuild.",
        )
        with gr.Row():
            ci_check_btn = gr.Button("Check status", scale=0, min_width=140)
            ci_run_btn   = gr.Button("Build / Rebuild index", variant="primary")
            ci_stop_btn  = gr.Button(
                "Stop", interactive=False, elem_classes="stop-btn", scale=0, min_width=80
            )
        ci_log = gr.Textbox(
            label="Progress",
            lines=10,
            interactive=False,
            autoscroll=True,
        )
        ci_check_btn.click(
            fn=corpus_index_status,
            inputs=[ci_corpus_dir, ci_checkpoint],
            outputs=[ci_status],
        )
        ci_event = ci_run_btn.click(
            fn=run_build_index,
            inputs=[ci_corpus_dir, ci_checkpoint, ci_vocab],
            outputs=[ci_log, ci_run_btn, ci_stop_btn],
        )
        ci_stop_btn.click(fn=stop_build_index, inputs=[], outputs=[], cancels=[ci_event])
        corpus_tab.select(fn=_refresh_corpus_dirs, outputs=[ci_corpus_dir])
        corpus_tab.select(fn=_refresh_ckpts_all, outputs=[ci_checkpoint])
