"""Agent and manual-checkpoint loading for the chat UI."""

from pathlib import Path
from typing import Optional

import gradio as gr

from grimoire_ai.ui.shared import (
    _index_is_fresh,
    corpus_files_key,
    _scan_files,
    _semantic_index_dir,
    _semantic_index_dir_external,
)


def _refresh_lora_choices():
    return gr.update(choices=_scan_files("checkpoints/", "*.lora", recursive=True))


_AGENTS_JSON = "agents.json"


def _load_agent_names() -> list[str]:
    """Return agent choices for the dropdown.

    Prepends 'Auto-route' when the registry contains agents, so the router
    option is always at the top.
    """
    try:
        from grimoire_ai.agents.registry import AgentRegistry
        names = AgentRegistry(_AGENTS_JSON).display_names()
        return (["Auto-route"] + names) if names else []
    except (FileNotFoundError, ValueError):
        return []


def _preview_agent_config(display_name: str) -> tuple:
    """Pre-fill generation sliders and path fields when an agent is selected.

    Returns updates for:
      chat_routing_threshold, chat_temp, chat_top_k, chat_top_p,
      chat_tokens, chat_corpus_dir, chat_lora, chat_ckpt, chat_adaptive_temp,
      chat_loop_guard
    """
    _no_change = (
        gr.update(), gr.update(), gr.update(), gr.update(),
        gr.update(), gr.update(), gr.update(), gr.update(),
        gr.update(),
    )

    is_auto_route = display_name == "Auto-route"

    # For Auto-route there is no single agent config to preview.
    if is_auto_route or not display_name:
        return (gr.update(visible=is_auto_route),) + _no_change

    try:
        from grimoire_ai.agents.registry import AgentRegistry
        cfg = AgentRegistry(_AGENTS_JSON).get_by_display_name(display_name)
    except Exception:
        return (gr.update(visible=False),) + _no_change

    gc = cfg.gen_config  # may be empty dict

    def _from_gc(key):
        return gr.update(value=gc[key]) if key in gc else gr.update()

    return (
        gr.update(visible=False),                                   # chat_routing_threshold
        _from_gc("temperature"),                                    # chat_temp
        _from_gc("top_k"),                                         # chat_top_k
        _from_gc("top_p"),                                         # chat_top_p
        _from_gc("max_new_tokens"),                                 # chat_tokens
        gr.update(value=cfg.corpus_dirs[0]) if cfg.corpus_dirs     # chat_corpus_dir
            else gr.update(),
        gr.update(value=cfg.lora_path or ""),                      # chat_lora
        gr.update(value=cfg.checkpoint),                           # chat_ckpt
        _from_gc("adaptive_temperature"),                           # chat_adaptive_temp
        gr.update(value=gc.get("loop_guard_max_repeats", 0) > 0),   # chat_loop_guard
    )


# ---------------------------------------------------------------------------
# Shared loading helpers
# ---------------------------------------------------------------------------

def _attach_optional_components(
    engine,
    *,
    math_tool_enabled: bool,
    stat_block_constraint_enabled: bool,
    reranker: str,
    rerank_candidates: int,
    crag_enabled: bool,
    crag_lower_threshold: float,
    crag_upper_threshold: float,
) -> Optional[str]:
    """Attach the optional add-ons selected in the sidebar to *engine*.

    Shared by every load path (single agent, Auto-route's underlying engine,
    manual checkpoint). Returns an error message when the reranker's optional
    dependency is missing, otherwise ``None``.
    """
    if math_tool_enabled:
        from grimoire_ai.tools.math_tool import MathTool
        engine.math_tool = MathTool()
    if stat_block_constraint_enabled:
        from grimoire_ai.llm.inference.constrained_decoding import StatBlockConstraint
        engine.stat_block_constraint = StatBlockConstraint(engine.tokenizer)
    if reranker != "None":
        from grimoire_ai.llm.inference.reranker import CROSS_ENCODER_MODELS, Reranker, make_cross_encoder_score_fn
        try:
            # Pass the engine's own resolved device explicitly rather
            # than letting the reranker auto-detect independently -- an
            # explicit device the engine was pinned to (e.g. "cpu" for
            # quantization) must not be silently overridden by the
            # reranker picking CUDA/MPS on its own.
            score_fn = make_cross_encoder_score_fn(CROSS_ENCODER_MODELS[reranker], device=engine.device)
        except ImportError as exc:
            return str(exc)
        engine.reranker = Reranker(score_fn)
        engine.rerank_candidates = rerank_candidates
    if crag_enabled:
        from grimoire_ai.llm.inference.crag import CragFilter
        engine.crag_filter = CragFilter(lower_threshold=crag_lower_threshold, upper_threshold=crag_upper_threshold)
    return None


def _load_or_build_external_index(
    corpus_dirs: list[str],
    documents: list[tuple[str, str]],
    encoder_model_id: str,
    embed_fn,
    index_key: str = "",
):
    """Return a ``SemanticRetriever`` over *documents* using an external encoder.

    Reuses the persistent on-disk index when it is fresh, otherwise embeds
    from scratch and saves the result for next time. The cache is keyed by
    encoder (not checkpoint/LoRA -- an external encoder's embeddings don't
    depend on either). Cache read/write failures are non-fatal.
    """
    from grimoire_ai.llm.inference.semantic import SemanticRetriever

    index_dir = _semantic_index_dir_external(corpus_dirs, encoder_model_id, index_key)
    if index_dir and _index_is_fresh(index_dir, corpus_dirs, ""):
        try:
            retriever = SemanticRetriever.from_index(index_dir, embed_fn=embed_fn)
            if retriever.size > 0:
                return retriever
        except Exception:
            pass

    retriever = SemanticRetriever(embed_fn=embed_fn)
    for text, source in documents:
        retriever.add_text(text, source=source)
    retriever.index()
    if index_dir:
        try:
            from grimoire_ai.llm.inference.rag_index import RagIndex
            hashes = RagIndex.compute_source_hashes(corpus_dirs, "", cache_dir=index_dir)
            retriever.save_index(index_dir, source_hashes=hashes)
        except Exception:
            pass
    return retriever


def _load_or_build_model_index(
    engine,
    corpus_dirs: list[str],
    documents: list[tuple[str, str]],
    checkpoint: str,
    lora_path: str,
    index_key: str = "",
):
    """Ground *engine* in *documents* using the model's own decoder embeddings.

    Reuses the persistent on-disk index when it is fresh for this exact
    checkpoint + LoRA adapter, otherwise embeds from scratch (which attaches
    the new retriever to ``engine.corpus``) and saves it for next time.
    Cache read/write failures are non-fatal. Returns the attached retriever.
    """
    from grimoire_ai.llm.inference.semantic import SemanticRetriever

    index_dir = _semantic_index_dir(corpus_dirs, index_key)
    if index_dir and _index_is_fresh(index_dir, corpus_dirs, checkpoint, lora_path):
        try:
            retriever = SemanticRetriever.from_index(index_dir, embed_fn=engine.embed)
            if retriever.size > 0:
                engine.corpus = retriever
                return retriever
        except Exception:
            pass

    retriever = engine.build_semantic_corpus(documents)
    if index_dir:
        try:
            from grimoire_ai.llm.inference.rag_index import RagIndex
            hashes = RagIndex.compute_source_hashes(
                corpus_dirs, checkpoint, lora_path=lora_path or None, cache_dir=index_dir,
            )
            retriever.save_index(index_dir, source_hashes=hashes)
        except Exception:
            pass
    return retriever


# ---------------------------------------------------------------------------
# Load handlers
# ---------------------------------------------------------------------------

def load_agent(
    display_name: str,
    encoder: str = "Model (decoder embeddings)",
    retrieval_threshold: Optional[float] = None,
    quantize: bool = False,
    math_tool_enabled: bool = False,
    routing_threshold: float = 0.05,
    stat_block_constraint_enabled: bool = False,
    reranker: str = "None",
    rerank_candidates: int = 20,
    crag_enabled: bool = False,
    crag_lower_threshold: float = 0.3,
    crag_upper_threshold: float = 0.7,
) -> tuple[object, object, str, str, str]:
    """Load an agent by display name, applying the chosen retrieval backend.

    When *display_name* is ``"Auto-route"`` a ``MultiAgentEngine`` is built
    that scores each query against every agent's corpus and routes to the
    best match.

    Returns (engine, conv_state, status, checkpoint_path, vocab_path).
    The last two values are passed back so the manual path fields reflect what
    was actually loaded.
    """
    from grimoire_ai.agents.registry import AgentRegistry
    from grimoire_ai.llm.inference.semantic import EXTERNAL_ENCODERS, make_external_embed_fn
    from grimoire_ai.state.conversation import ConversationState

    registry = AgentRegistry(_AGENTS_JSON)
    addons = dict(
        math_tool_enabled=math_tool_enabled,
        stat_block_constraint_enabled=stat_block_constraint_enabled,
        reranker=reranker,
        rerank_candidates=rerank_candidates,
        crag_enabled=crag_enabled,
        crag_lower_threshold=crag_lower_threshold,
        crag_upper_threshold=crag_upper_threshold,
    )

    # ---- Auto-route: build MultiAgentEngine --------------------------------
    if display_name == "Auto-route":
        try:
            engine = registry.build_multi_agent_engine(threshold=routing_threshold, quantize=quantize)
        except Exception as exc:
            return None, None, f"Failed to build router: {exc}", "", ""
        engine._engine.retrieval_threshold = retrieval_threshold
        error = _attach_optional_components(engine._engine, **addons)
        if error:
            return None, None, error, "", ""
        default_cfg = registry.get(registry.default_key)
        n_agents = len(registry.keys())
        return (
            engine,
            ConversationState(),
            f"Auto-routing across {n_agents} agent(s). Default: '{default_cfg.display_name}'.",
            default_cfg.checkpoint,
            default_cfg.vocab,
        )

    cfg = registry.get_by_display_name(display_name)

    use_lexical  = encoder == "Lexical (Jaccard)"
    use_external = encoder in EXTERNAL_ENCODERS

    # build_engine loads the agent's corpus with its configured backend
    # (lexical or fts5). A semantic encoder replaces a lexical corpus below;
    # an fts5 corpus is kept, since the agent asked for that backend.
    engine = registry.build_engine(cfg.key, quantize=quantize)
    engine.retrieval_threshold = retrieval_threshold
    error = _attach_optional_components(engine, **addons)
    if error:
        return None, None, error, cfg.checkpoint, cfg.vocab

    backend_note = ""
    if not use_lexical and engine.corpus is not None and cfg.retrieval_backend == "fts5":
        backend_note = " Retrieval: fts5 from agents.json; the embedding backend is not used."
    elif not use_lexical and engine.corpus is not None:
        # The agent's own file set: corpus_dirs filtered by corpus_include,
        # resolved via the registry so paths are correct regardless of cwd.
        resolved_dirs = [str(registry._resolve(d)) for d in cfg.corpus_dirs or []]
        corpus_files = registry.corpus_files(cfg.key)
        documents: list[tuple[str, str]] = [
            (f.read_text(encoding="utf-8", errors="replace"), f.stem) for f in corpus_files
        ]
        # Only a filtered set needs its own index directory; an unfiltered one
        # keeps the directory a manual load of the same corpus uses.
        index_key = corpus_files_key(corpus_files) if cfg.corpus_include else ""

        if documents:
            if use_external:
                try:
                    embed_fn = make_external_embed_fn(EXTERNAL_ENCODERS[encoder])
                except ImportError as exc:
                    return None, None, str(exc), cfg.checkpoint, cfg.vocab
                engine.corpus = _load_or_build_external_index(
                    resolved_dirs, documents, EXTERNAL_ENCODERS[encoder], embed_fn,
                    index_key=index_key,
                )
            else:
                resolved_ckpt = str(registry._resolve(cfg.checkpoint))
                resolved_lora = str(registry._resolve(cfg.lora_path)) if cfg.lora_path else ""
                _load_or_build_model_index(
                    engine, resolved_dirs, documents, resolved_ckpt, resolved_lora,
                    index_key=index_key,
                )

    state = ConversationState()
    return (
        engine,
        state,
        f"Agent '{cfg.display_name}' loaded ({encoder}).{backend_note}  {cfg.description}",
        cfg.checkpoint,
        cfg.vocab,
    )


def load_engine(
    checkpoint_path: str,
    vocab_path: str,
    corpus_dir: str = "",
    encoder: str = "Model (decoder embeddings)",
    retrieval_threshold: Optional[float] = None,
    quantize: bool = False,
    lora_path: str = "",
    math_tool_enabled: bool = False,
    stat_block_constraint_enabled: bool = False,
    reranker: str = "None",
    rerank_candidates: int = 20,
    crag_enabled: bool = False,
    crag_lower_threshold: float = 0.3,
    crag_upper_threshold: float = 0.7,
) -> tuple[object, object, str, object]:
    """Load an ``InferenceEngine`` and a fresh ``ConversationState``.

    Returns ``(engine, conv_state, status, quantize)``; the last value is the
    effective quantize flag (forced off when a LoRA adapter is given) so the
    checkbox reflects what was actually loaded, or ``gr.update()`` on error.

    When ``corpus_dir`` points at a directory of ``.txt`` files, the engine is
    grounded in that corpus using the retrieval backend selected by ``encoder``:

    - ``"Model (decoder embeddings)"``: the trained transformer's own
      mean-pooled hidden states — the native hybrid path.
    - ``"MiniLM (all-MiniLM-L6-v2)"`` / ``"MPNet (all-mpnet-base-v2)"``:
      a dedicated sentence-transformers encoder.  Downloads ~90 MB on first
      use; requires ``pip install -e ".[encoder]"``.
    - ``"Lexical (Jaccard)"``: stemmed n-gram index with Jaccard scoring —
      no neural embedding, CPU-only, instant startup.

    When ``corpus_dir`` is blank the engine runs ungrounded.
    """
    from grimoire_ai.corpus.corpus import GrimoireCorpus
    from grimoire_ai.llm.inference.engine import InferenceEngine
    from grimoire_ai.llm.inference.semantic import EXTERNAL_ENCODERS, make_external_embed_fn
    from grimoire_ai.state.conversation import ConversationState

    checkpoint_path = (checkpoint_path or "").strip()
    if not checkpoint_path:
        return None, None, "No checkpoint path specified.", gr.update()

    corpus_dir = (corpus_dir or "").strip()
    use_lexical = encoder == "Lexical (Jaccard)"
    use_external = encoder in EXTERNAL_ENCODERS

    documents: list[tuple[str, str]] = []
    lexical_corpus = None
    status_suffix = ""

    if corpus_dir:
        path = Path(corpus_dir)
        if not path.is_dir():
            return None, None, f"Corpus directory not found: {corpus_dir}", gr.update()
        for txt_file in sorted(path.glob("*.txt")):
            text = txt_file.read_text(encoding="utf-8")
            documents.append((text, txt_file.stem))
            if use_lexical:
                if lexical_corpus is None:
                    lexical_corpus = GrimoireCorpus()
                lexical_corpus.add_text(text, source=txt_file.stem)
        if not documents:
            return None, None, f"No .txt files found in {corpus_dir}", gr.update()

    lora_path = (lora_path or "").strip()
    # LoRA adapters are incompatible with int8-quantized engines; silently
    # disable quantization when a LoRA path is provided so load_lora() succeeds.
    if lora_path:
        quantize = False

    engine = InferenceEngine(
        checkpoint_path=checkpoint_path,
        tokenizer_path=vocab_path,
        corpus=lexical_corpus,
        retrieval_threshold=retrieval_threshold if corpus_dir else None,
        quantize=quantize,
    )
    error = _attach_optional_components(
        engine,
        math_tool_enabled=math_tool_enabled,
        stat_block_constraint_enabled=stat_block_constraint_enabled,
        reranker=reranker,
        rerank_candidates=rerank_candidates,
        crag_enabled=crag_enabled,
        crag_lower_threshold=crag_lower_threshold,
        crag_upper_threshold=crag_upper_threshold,
    )
    if error:
        return None, None, error, gr.update()

    if lora_path:
        try:
            engine.load_lora(lora_path)
        except Exception as exc:
            return None, None, f"Failed to load LoRA adapter: {exc}", gr.update()

    if corpus_dir and not use_lexical:
        if use_external:
            try:
                embed_fn = make_external_embed_fn(EXTERNAL_ENCODERS[encoder])
            except ImportError as e:
                return None, None, str(e), gr.update()
            retriever = _load_or_build_external_index(
                [corpus_dir], documents, EXTERNAL_ENCODERS[encoder], embed_fn,
            )
            engine.corpus = retriever
            backend_label = encoder
        else:
            # Default: model's own decoder embeddings — use persistent index when fresh.
            retriever = _load_or_build_model_index(
                engine, [corpus_dir], documents, checkpoint_path, lora_path,
            )
            backend_label = "model embeddings"
        engine.retrieval_threshold = retrieval_threshold
        status_suffix = (
            f" | {backend_label}: {retriever.size} passage(s) "
            f"from {len(documents)} file(s)"
        )
    elif corpus_dir:
        status_suffix = f" | lexical (Jaccard): {len(documents)} file(s)"

    if lora_path:
        status_suffix += f" | LoRA adapter: {lora_path}"

    state = ConversationState()
    return engine, state, f"Model loaded from {checkpoint_path}{status_suffix}", quantize
