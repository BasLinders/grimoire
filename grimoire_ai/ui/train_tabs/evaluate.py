"""Evaluate tab: perplexity/BPC, retrieval hit-rate and Q&A quiz against a checkpoint."""

import threading
from pathlib import Path
from typing import Generator, Optional

import gradio as gr

from grimoire_ai.ui.shared import (
    _ENCODER_CHOICES,
    _index_is_fresh,
    _refresh_ckpts_all,
    _refresh_corpus_dirs,
    _semantic_index_dir,
)
from grimoire_ai.ui.train_tabs.streaming import _signal_stop, _stream_task, _wrap_with_buttons


def run_eval_ui(
    checkpoint_path: str,
    vocab_path: str,
    corpus_dir: str,
    corpus_bin: str,
    quiz_path: str,
    encoder: str,
    quantize: bool,
    max_ppl_batches: int,
    device: str = "Auto",
    lora_path: str = "",
    quiz_repetition_penalty: float = 1.0,
    math_tool_enabled: bool = False,
    retrieval_threshold: Optional[float] = None,
) -> Generator[tuple, None, None]:
    """Run the evaluation harness and stream progress."""
    from grimoire_ai.llm.inference.engine import InferenceEngine
    from grimoire_ai.llm.eval.harness import run_eval
    from grimoire_ai.llm.inference.semantic import (
        EXTERNAL_ENCODERS, SemanticRetriever, make_external_embed_fn,
    )

    checkpoint_path = checkpoint_path.strip()
    vocab_path = vocab_path.strip()
    corpus_dir = corpus_dir.strip()
    corpus_bin = corpus_bin.strip()
    quiz_path = quiz_path.strip()
    lora_path = (lora_path or "").strip()
    device_arg = None if device == "Auto" else device.lower()
    # LoRA adapters are incompatible with int8-quantized engines; silently
    # disable quantization when a LoRA path is provided so load_lora() succeeds.
    if lora_path:
        quantize = False

    if not checkpoint_path or not vocab_path:
        def _task(on_progress):
            raise ValueError("Checkpoint and vocabulary paths are required.")
        yield from _wrap_with_buttons(_stream_task(_task))
        return

    stop_event = threading.Event()

    def _task(on_progress):
        on_progress("Loading model …")
        math_tool = None
        if math_tool_enabled:
            from grimoire_ai.tools.math_tool import MathTool
            math_tool = MathTool()
        engine = InferenceEngine(
            checkpoint_path=checkpoint_path,
            tokenizer_path=vocab_path,
            quantize=quantize,
            device=device_arg,
            math_tool=math_tool,
            retrieval_threshold=retrieval_threshold,
        )
        on_progress(f"Model loaded on {engine.device}  ({engine.model.num_parameters():,} params)")

        if lora_path:
            try:
                engine.load_lora(lora_path)
            except Exception as exc:
                raise ValueError(f"Failed to load LoRA adapter: {exc}") from exc
            on_progress(f"LoRA adapter loaded: {lora_path}")

        use_lexical  = encoder == "Lexical (Jaccard)"
        use_external = encoder in EXTERNAL_ENCODERS

        if corpus_dir and Path(corpus_dir).is_dir():
            txt_files = sorted(Path(corpus_dir).glob("*.txt"))
            if txt_files:
                if use_external:
                    # External sentence encoders are independent of the
                    # checkpoint/LoRA, so there's no cache-staleness key to
                    # reuse here (unlike the model-embeddings path below) —
                    # always re-embed. They're also typically faster than a
                    # forward pass through the Grimoire model for this corpus
                    # size, so that's an acceptable cost for an eval run.
                    on_progress(f"Loading {encoder} …")
                    try:
                        embed_fn = make_external_embed_fn(EXTERNAL_ENCODERS[encoder])
                    except ImportError as exc:
                        raise ValueError(str(exc)) from exc
                    documents = [
                        (txt.read_text(encoding="utf-8"), txt.stem) for txt in txt_files
                    ]
                    on_progress(f"Embedding {len(documents)} file(s) with {encoder} …")
                    retriever = SemanticRetriever(embed_fn=embed_fn)
                    for text, source in documents:
                        retriever.add_text(text, source=source)
                    retriever.index(stop_event=stop_event, on_progress=on_progress)
                    engine.corpus = retriever
                elif not use_lexical:
                    documents: list[tuple[str, str]] = [
                        (txt.read_text(encoding="utf-8"), txt.stem) for txt in txt_files
                    ]
                    # Embedding every passage in a large corpus from scratch is
                    # the slowest step in this pipeline (one forward pass per
                    # batch). Reuse the same on-disk RagIndex + staleness check
                    # as the chat app so re-running eval against an unchanged
                    # corpus doesn't pay that cost every time.
                    index_dir = _semantic_index_dir([corpus_dir])
                    loaded_ok = False
                    if index_dir and _index_is_fresh(index_dir, [corpus_dir], checkpoint_path, lora_path):
                        on_progress("Loading cached semantic index …")
                        try:
                            engine.corpus = SemanticRetriever.from_index(index_dir, embed_fn=engine.embed)
                            loaded_ok = engine.corpus.size > 0
                        except Exception:
                            loaded_ok = False
                    if not loaded_ok:
                        speed_hint = "this can take a while on CPU" if engine.device == "cpu" else "fast on GPU"
                        on_progress(
                            f"No cached index — embedding {len(documents)} file(s) "
                            f"({speed_hint}) …"
                        )
                        retriever = engine.build_semantic_corpus(
                            documents, stop_event=stop_event, on_progress=on_progress,
                        )
                        if index_dir:
                            try:
                                from grimoire_ai.llm.inference.rag_index import RagIndex
                                hashes = RagIndex.compute_source_hashes(
                                    [corpus_dir], checkpoint_path, lora_path=lora_path or None,
                                    cache_dir=index_dir,
                                )
                                retriever.save_index(index_dir, source_hashes=hashes)
                                on_progress("Semantic index cached for future runs.")
                            except Exception:
                                pass
                else:
                    # Read and index one file at a time rather than loading every
                    # document's full text into memory up front — on large corpora
                    # (thousands of files) holding the whole batch alongside the
                    # growing index can exhaust RAM and force the OS to swap,
                    # which looks identical to a hang from the UI.
                    on_progress(f"Building lexical corpus over {len(txt_files)} file(s) …")
                    from grimoire_ai.corpus.corpus import GrimoireCorpus
                    corpus = GrimoireCorpus()
                    for i, txt in enumerate(txt_files):
                        corpus.add_text(txt.read_text(encoding="utf-8"), source=txt.stem)
                        if i == 0 or (i + 1) % 20 == 0 or i == len(txt_files) - 1:
                            on_progress(f"  {i + 1}/{len(txt_files)} file(s) indexed …")
                    engine.corpus = corpus
                    on_progress(f"Lexical corpus loaded: {len(txt_files)} file(s).")

        run_eval(
            engine=engine,
            corpus_bin=corpus_bin or None,
            quiz_path=quiz_path or None,
            output_dir="data/eval",
            max_perplexity_batches=int(max_ppl_batches),
            quiz_repetition_penalty=float(quiz_repetition_penalty),
            on_progress=on_progress,
            stop_event=stop_event,
        )

    yield from _wrap_with_buttons(_stream_task(_task, stop_key="eval", stop_event=stop_event))


def stop_eval() -> None:
    """Signal all running evaluation tasks to stop."""
    _signal_stop("eval")


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------


def build_evaluate_tab(dp: dict, ckpts_all: list[str], corpus_dirs: list[str]) -> None:
    """Build the Evaluate tab inside the enclosing ``gr.Blocks``."""
    with gr.Tab("Evaluate") as evaluate_tab:
        gr.Markdown(
            "Run the evaluation suite on a checkpoint: **perplexity / BPC** on a "
            "held-out corpus slice, **retrieval hit-rate** over a fixed query set, "
            "and a **factual Q&A quiz** with keyword-recall scoring.  "
            "Results are saved to `data/eval/` as a timestamped JSON file."
        )
        with gr.Row():
            ev_checkpoint = gr.Dropdown(
                choices=ckpts_all,
                value="",
                label="Checkpoint (.pt)",
                allow_custom_value=True,
                info="Model to evaluate.",
            )
            ev_vocab = gr.Textbox(
                label="Vocabulary (.json)",
                value="data/tokenizer/bpe.json",
                info="BPE vocabulary used at training time.",
            )
            ev_lora = gr.Textbox(
                label="LoRA adapter (.lora) — optional",
                placeholder="checkpoints/finetune/step_0000500.lora",
                info="Apply a LoRA adapter on top of the checkpoint before evaluating.",
            )
        with gr.Row():
            ev_corpus_dir = gr.Dropdown(
                choices=corpus_dirs,
                value="",
                label="Corpus directory — retrieval eval (optional)",
                allow_custom_value=True,
                info="Directory of .txt files. Required for retrieval hit-rate.",
            )
            ev_corpus_bin = gr.Textbox(
                label="Corpus binary — perplexity eval (optional)",
                placeholder="data/processed/corpus.bin",
                info="Tokenised .bin file from Preprocess. Required for perplexity / BPC.",
            )
        ev_quiz = gr.Textbox(
            label="Quiz file (optional)",
            placeholder="scripts/eval/data/saga_quiz.jsonl",
            info=(
                "JSONL file with {user, assistant, keywords} examples. "
                "Defaults to the built-in Saga quiz when left blank."
            ),
        )
        ev_repetition_penalty = gr.Number(
            label="Quiz repetition penalty",
            value=1.0,
            info="Penalty (>1.0) on already-generated tokens during quiz generation, "
                 "to discourage repetition loops. 1.0 disables it (matches prior behaviour). "
                 "Try 1.2-1.3 to see how much of a repetition pattern is decoding-time vs "
                 "something that needs more training.",
        )
        with gr.Row():
            ev_encoder = gr.Dropdown(
                choices=_ENCODER_CHOICES,
                value="Model (decoder embeddings)",
                label="Embedding backend",
                info="How corpus passages are matched to questions for retrieval. "
                     "Model: the trained transformer's own embeddings — no extra install, "
                     "but may be less discriminative early in training. "
                     "MiniLM/MPNet: dedicated sentence encoders, independent of the "
                     "checkpoint — requires pip install -e \".[encoder]\". "
                     "Lexical: fast word-overlap matching, no neural embedding.",
            )
            ev_retrieval_threshold = gr.Slider(
                minimum=-1.0, maximum=1.0, value=0.0, step=0.05,
                label="Retrieval threshold",
                info="Minimum top-1 score for retrieved context to be injected. "
                     "Previously unset here, meaning every quiz question got the "
                     "top-1 passage injected unconditionally — even an irrelevant one. "
                     "Cosine scores live in [-1, 1]; raise this if low-confidence "
                     "matches seem to be confusing answers rather than grounding them.",
            )
            ev_quantize = gr.Checkbox(
                label="int8 quantization (CPU only)",
                value=dp["quantize"],
                info="Quantize model weights to int8 before evaluation — reduces memory use.",
            )
            ev_max_ppl = gr.Number(
                label="Max perplexity batches",
                value=50,
                precision=0,
                info="0 = evaluate the full held-out split. 50 batches ≈ 30–60 s on CPU.",
            )
            ev_device = gr.Dropdown(
                choices=["Auto", "CPU", "CUDA", "MPS"],
                value="Auto",
                label="Device",
                info="Auto picks CUDA (NVIDIA) if available, otherwise MPS "
                     "(Apple Silicon), otherwise CPU.",
            )
            ev_math_tool = gr.Checkbox(
                label="Enable math tool",
                value=False,
                info="Detect arithmetic/probability in quiz questions and inject the "
                     "computed result as context, and resolve <TOOL:python> tags in "
                     "responses — same tool available in the chat app.",
            )
        with gr.Row():
            ev_run_btn  = gr.Button("Run evaluation", variant="primary")
            ev_stop_btn = gr.Button("Stop", interactive=False, elem_classes=["stop-btn"])
        ev_log = gr.Textbox(
            label="Evaluation log",
            lines=24,
            interactive=False,
            autoscroll=True,
        )
        ev_event = ev_run_btn.click(
            fn=run_eval_ui,
            inputs=[
                ev_checkpoint, ev_vocab, ev_corpus_dir, ev_corpus_bin,
                ev_quiz, ev_encoder, ev_quantize, ev_max_ppl, ev_device, ev_lora,
                ev_repetition_penalty, ev_math_tool, ev_retrieval_threshold,
            ],
            outputs=[ev_log, ev_run_btn, ev_stop_btn],
        )
        ev_stop_btn.click(fn=stop_eval, inputs=[], outputs=[], cancels=[ev_event])
        evaluate_tab.select(fn=_refresh_ckpts_all, outputs=[ev_checkpoint])
        evaluate_tab.select(fn=_refresh_corpus_dirs, outputs=[ev_corpus_dir])
