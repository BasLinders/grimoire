"""Preprocess tab: train the BPE tokenizer and write the corpus binary."""

import threading
from typing import Generator, Optional

import gradio as gr

from grimoire_ai.ui.train_tabs.streaming import _signal_stop, _stream_task, _wrap_with_buttons


def _parse_weight_patterns(text: str) -> Optional[list[tuple[str, float]]]:
    """Parse a "one GLOB:WEIGHT rule per line" textbox into weight_rules.

    Blank lines and lines starting with ``#`` are ignored. Returns ``None``
    (not an empty list) when there are no usable rules, so callers can pass
    the result straight through to ``preprocess(weight_rules=...)`` and get
    today's unweighted behaviour when the field is left blank.
    """
    if not text or not text.strip():
        return None
    rules: list[tuple[str, float]] = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        pattern, _, weight_str = line.rpartition(":")
        if not pattern:
            raise ValueError(f"Weight pattern line must be GLOB:WEIGHT, got {line!r}")
        try:
            rules.append((pattern, float(weight_str)))
        except ValueError:
            raise ValueError(f"Weight in {line!r} must be a number") from None
    return rules or None


def _parse_input_dirs(text: str) -> list[str]:
    """Parse a "one directory (or file) per line" textbox into input_path.

    Lets the Preprocess tab combine sibling corpus directories -- e.g. a
    base scrape plus a derived/synthetic directory kept separate on disk
    -- into one build the same way the CLI's repeatable --input does.
    """
    paths = [line.strip() for line in text.splitlines() if line.strip()]
    if not paths:
        raise ValueError("At least one input directory is required.")
    return paths


def run_preprocess(
    input_dirs: str,
    output_path: str,
    vocab_path: str,
    vocab_size: int,
    bpe_sample_size: Optional[float],  # gr.Number delivers float; None when field is cleared
    weight_patterns: str = "",
) -> Generator[str, None, None]:
    """Train BPE tokenizer and write corpus binary; stream progress live."""
    from grimoire_ai.llm.data.preprocessing import preprocess

    stop_event = threading.Event()

    n_sample: Optional[int] = int(bpe_sample_size) if bpe_sample_size else None

    def _task(on_progress):
        weight_rules = _parse_weight_patterns(weight_patterns)
        preprocess(
            input_path=_parse_input_dirs(input_dirs),
            output_path=output_path.strip(),
            vocab_path=vocab_path.strip(),
            vocab_size=int(vocab_size),
            bpe_sample_size=n_sample,
            weight_rules=weight_rules,
            on_progress=on_progress,
        )

    yield from _wrap_with_buttons(_stream_task(_task, stop_key="preprocess", stop_event=stop_event))


def stop_preprocess() -> None:
    """Signal all running preprocess tasks to stop."""
    _signal_stop("preprocess")


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------


def build_preprocess_tab() -> None:
    """Build the Preprocess tab inside the enclosing ``gr.Blocks``."""
    with gr.Tab("Preprocess"):
        gr.Markdown(
            "Train the BPE tokenizer on raw `.txt` files and write a binary "
            "corpus ready for pre-training.  Run this once before Pre-train."
        )
        with gr.Row():
            pp_input = gr.Textbox(
                label="Input directories (.txt files, one per line)",
                value="data/corpus/saga/",
                lines=2,
                info="Combine sibling corpus directories into one build "
                     "without merging them on disk -- e.g. add "
                     "data/corpus/saga_derived/ on its own line.",
            )
            pp_output = gr.Textbox(
                label="Output corpus binary (.bin)",
                value="data/processed/corpus.bin",
            )
        with gr.Row():
            pp_vocab = gr.Textbox(
                label="Vocabulary path (.json)",
                value="data/tokenizer/bpe.json",
                info="Trained and saved here on first run; reloaded on subsequent runs.",
            )
            pp_vocab_size = gr.Number(
                label="Vocabulary size",
                value=16384,
                precision=0,
                info="How many unique word-pieces the tokenizer learns. 16 384 is a good default; only used when training a new tokenizer.",
            )
        with gr.Row():
            pp_bpe_sample = gr.Number(
                label="BPE sample size",
                value=500,
                precision=0,
                info="Max files sampled for BPE vocabulary training. 500 covers typical domain corpora well. Set to 0 to use all files.",
            )
        with gr.Accordion("Source weighting (optional)", open=False):
            gr.Markdown(
                "Mark files that matter more for training — e.g. D&D-specific "
                "content vs. bulk literature added purely for token volume. "
                "This does **not** change the corpus itself; it writes two "
                "sidecar files next to the output binary "
                "(`<output>.doc_end_offsets.npy`, `<output>.doc_weights.npy`) "
                "that the Pre-train tab's **Build sample weights** button "
                "turns into a `WeightedRandomSampler` weights file. Leave "
                "blank for today's unweighted behaviour."
            )
            pp_weight_patterns = gr.Textbox(
                label="Weight rules (one GLOB:WEIGHT per line)",
                lines=4,
                placeholder="rpg_*:3\ndnd_*:3\n5etools_*:2\nsrd_*:2\nopen5e_*:2\ngutenberg_*:1",
                info="Matched against each file's name (fnmatch), first matching rule wins. Unmatched files default to weight 1.0.",
            )
        with gr.Row():
            pp_run_btn  = gr.Button("Start preprocessing", variant="primary")
            pp_stop_btn = gr.Button(
                "Stop", interactive=False, elem_classes="stop-btn", scale=0, min_width=80
            )
        pp_log_box = gr.Textbox(
            label="Progress",
            lines=16,
            interactive=False,
            autoscroll=True,
        )
        pp_event = pp_run_btn.click(
            fn=run_preprocess,
            inputs=[pp_input, pp_output, pp_vocab, pp_vocab_size, pp_bpe_sample, pp_weight_patterns],
            outputs=[pp_log_box, pp_run_btn, pp_stop_btn],
        )
        pp_stop_btn.click(fn=stop_preprocess, inputs=[], outputs=[], cancels=[pp_event])
