"""InferenceEngine: end-to-end query → response pipeline.

This is the public object that agents (Saga, planning assistant, etc.) use.
It owns all components — a loaded model, the BPE tokenizer, an optional
GrimoireCorpus, a PromptBuilder, and a GenerationConfig — and exposes a
single ``respond`` method.

Typical usage
-------------
    from grimoire_ai.llm.inference.engine import InferenceEngine

    engine = InferenceEngine(
        checkpoint_path="data/checkpoints/step_5000.pt",
        tokenizer_path="data/tokenizer/bpe.json",
    )
    print(engine.respond("What happens when a creature is grappled?"))

With corpus grounding
---------------------
    from grimoire_ai.corpus.corpus import GrimoireCorpus

    corpus = GrimoireCorpus()
    corpus.add_text(open("data/raw/dnd_srd.txt").read(), source="dnd_srd")

    engine = InferenceEngine(
        checkpoint_path="data/checkpoints/step_5000.pt",
        tokenizer_path="data/tokenizer/bpe.json",
        corpus=corpus,
    )
    print(engine.respond("grapple speed movement", top_k_corpus=5))
"""

import threading
from typing import TYPE_CHECKING, Callable, Iterable, Optional, Union

import torch

from grimoire_ai.corpus.corpus import GrimoireCorpus, QueryResult
from grimoire_ai.llm.device import select_device
from grimoire_ai.llm.inference.crag import has_confident_result
from grimoire_ai.llm.inference.prompt import PromptBuilder
from grimoire_ai.llm.inference.sampler import GenerationConfig, generate, generate_stream
from grimoire_ai.llm.inference.semantic import SemanticRetriever
from grimoire_ai.llm.model.config import TransformerConfig
from grimoire_ai.llm.model.transformer import GrimoireTransformer
from grimoire_ai.llm.tokenizer.bpe import BytePairEncoder
from grimoire_ai.llm.tokenizer.special_tokens import AST_ID, BOS_ID, EOS_ID, PAD_ID
from grimoire_ai.llm.training.checkpoint import load_checkpoint

if TYPE_CHECKING:
    from grimoire_ai.llm.inference.constrained_decoding import StatBlockConstraint
    from grimoire_ai.llm.inference.crag import CragFilter
    from grimoire_ai.llm.inference.knn_lm import KNNLM
    from grimoire_ai.llm.inference.reranker import Reranker
    from grimoire_ai.tools.math_tool import MathTool


def _apply_int8_quantization(model: torch.nn.Module) -> torch.nn.Module:
    """Quantize all nn.Linear layers to int8, preferring torchao when available.

    Falls back to the legacy ``torch.ao.quantization.quantize_dynamic`` API
    (still present but deprecated in PyTorch ≥ 2.10) when torchao is not
    installed.  Install torchao with ``pip install grimoire-ai[quantize]`` to
    silence the deprecation warning and get the modern implementation.
    """
    try:
        import torchao
        from torchao.quantization import int8_dynamic_activation_int8_weight, quantize_
        quantize_(model, int8_dynamic_activation_int8_weight())
        return model
    except ImportError:
        import warnings
        import torch.nn as _nn
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=DeprecationWarning)
            return torch.quantization.quantize_dynamic(model, {_nn.Linear}, dtype=torch.qint8)


class InferenceEngine:
    """End-to-end inference pipeline for GrimoireTransformer.

    Loads a trained checkpoint, wires up all components, and exposes a
    single ``respond`` method that accepts a plain-text query and returns a
    plain-text response.

    Attributes:
        model: The loaded ``GrimoireTransformer`` in eval mode.
        tokenizer: The ``BytePairEncoder`` used to encode prompts and decode
            responses.
        corpus: Optional ``GrimoireCorpus`` for retrieval-augmented generation.
        prompt_builder: ``PromptBuilder`` configured with the tokenizer and
            context budget.
        gen_config: Default ``GenerationConfig`` used when ``respond`` is
            called without an explicit config override.
        device: PyTorch device string.
    """

    def __init__(
        self,
        checkpoint_path: str,
        tokenizer_path: str,
        corpus: Optional[Union[GrimoireCorpus, SemanticRetriever]] = None,
        gen_config: Optional[GenerationConfig] = None,
        max_context_tokens: int = 512,
        device: Optional[str] = None,
        retrieval_threshold: Optional[float] = None,
        quantize: bool = False,
        math_tool: Optional["MathTool"] = None,
        stat_block_constraint: Optional["StatBlockConstraint"] = None,
        reranker: Optional["Reranker"] = None,
        rerank_candidates: int = 20,
        crag_filter: Optional["CragFilter"] = None,
        corrective_retry: bool = False,
        knn_lm: Optional["KNNLM"] = None,
    ) -> None:
        """Load model and tokenizer from disk and prepare the engine.

        Args:
            checkpoint_path: Path to a ``.pt`` checkpoint written by
                ``save_checkpoint``.
            tokenizer_path: Path to a BPE vocabulary JSON written by
                ``BytePairEncoder.save``.
            corpus: Optional ``GrimoireCorpus`` or ``SemanticRetriever``.
                When provided, queries are routed through retrieval before
                generation.
            gen_config: Default generation hyperparameters.  Defaults to
                ``GenerationConfig()`` if ``None``.
            max_context_tokens: Token budget passed to ``PromptBuilder``.
                Must be at most ``model.config.max_seq_len``.
            device: PyTorch device (``"cpu"``, ``"cuda"``, ``"mps"``, etc.).
                Auto-detected when ``None``: CUDA if available, otherwise
                MPS on Apple Silicon, otherwise CPU.
            retrieval_threshold: Minimum score the top corpus result must
                reach for context to be injected into the prompt. When the
                best match scores below this value, the query is treated as
                pure-chat (no retrieval context). ``None`` (default) always
                injects context when a corpus is attached. For
                ``SemanticRetriever`` a value of ``0.0`` is a reasonable
                starting point (cosine scores are in ``[-1, 1]``); for
                ``GrimoireCorpus`` scores are Jaccard × frequency so a small
                positive value (e.g. ``0.1``) is more appropriate.
            quantize: Apply dynamic int8 quantization to all ``nn.Linear``
                layers after loading.  Reduces memory footprint roughly 4×
                and speeds up CPU inference.  Silently skipped on CUDA/MPS
                (where dynamic quantization is not supported by standard
                PyTorch).
            math_tool: Optional ``MathTool`` — when set, arithmetic in the
                query is injected as verified context and ``<TOOL:python>``
                tags in the response are resolved post-generation.
            stat_block_constraint: Optional ``StatBlockConstraint`` (see
                ``constrained_decoding.py``) — when set, restricts
                generation of recognized stat-block fields (Challenge
                Rating, XP, AC, HP) to well-formed values at decode time.
                Construct with ``StatBlockConstraint(self.tokenizer)`` after
                the engine loads, since it needs the trained tokenizer.
            reranker: Optional ``Reranker`` (see ``reranker.py``) — when
                set, ``_retrieve()`` fetches ``rerank_candidates`` passages
                from the first-stage retriever instead of just ``top_k``,
                rescores them all with the reranker, and returns only the
                top ``top_k`` after rescoring. ``None`` (default) leaves
                retrieval exactly as the first-stage retriever ranked it.
            rerank_candidates: Size of the first-stage candidate pool
                fetched before rescoring. Only consulted when ``reranker``
                is set — widening the pool is what lets reranking actually
                promote a passage the first-stage retriever ranked outside
                the final ``top_k``, not just reorder an already-truncated set.
            crag_filter: Optional ``CragFilter`` (see ``crag.py``) — when
                set, ``_retrieve()`` classifies every retrieved passage as
                Correct/Ambiguous/Incorrect (after reranking, if a reranker
                is also attached), drops Incorrect ones, and demotes
                Ambiguous ones (kept, but reordered after every Correct
                passage) before applying ``retrieval_threshold``'s top-1
                gate. Layers on top of that gate rather than replacing it —
                a per-passage classification, not a single all-or-nothing
                check. ``None`` (default) leaves every retrieved passage in
                place, unclassified.
            corrective_retry: When ``True``, ``_retrieve()`` issues one
                additional retrieval call with a widened candidate pool
                whenever the first attempt has no "Correct"-tier passage
                (see ``crag.py``'s ``has_confident_result``) — the
                unimplemented "other half" of CRAG (item #8 in
                ``docs/history/architecture_optimization.md``), using a local
                widened re-query instead of the original paper's
                web-search fallback. The retry's results are used only if
                they clear the confidence bar the first attempt didn't;
                otherwise the original results stand. At most one retry
                per call, never a loop. Requires ``crag_filter`` to be
                set — the confidence check is undefined without it.
            knn_lm: Optional ``KNNLM`` (see ``knn_lm.py``) — when set, every
                generation call (``respond``, ``chat``, ``chat_stream``)
                builds a scoped kNN store from the retrieved context block
                and rescores next-token logits against it. Load with
                ``KNNLM.load(path, expected_checkpoint_tag=checkpoint_tag(
                checkpoint_path))`` so a gate fitted to other weights is
                rejected. A no-op for turns with no retrieved context.
                ``None`` (default) leaves generation unchanged.

        Raises:
            ValueError: If ``corrective_retry`` is ``True`` but
                ``crag_filter`` is ``None``.
        """
        if corrective_retry and crag_filter is None:
            raise ValueError(
                "corrective_retry=True requires crag_filter to be set -- "
                "the confidence check it relies on has no meaning without one."
            )

        self.device = select_device(device)
        device = self.device

        # Load checkpoint and reconstruct the model.
        ckpt = load_checkpoint(checkpoint_path)
        config = TransformerConfig.from_dict(ckpt["config"])
        self.model = GrimoireTransformer(config)
        self.model.load_state_dict(ckpt["model"])
        self.model.to(device)
        self.model.eval()

        self._checkpoint_path = checkpoint_path

        if quantize and device == "cpu":
            self.model = _apply_int8_quantization(self.model)
        self.quantized = quantize and device == "cpu"

        # Load tokenizer.
        self.tokenizer = BytePairEncoder.load(tokenizer_path)

        self.corpus = corpus
        self.retrieval_threshold = retrieval_threshold
        # A prompt can never usefully exceed the model's context window; clamp
        # so PromptBuilder never emits a prompt that generate() would silently
        # left-truncate (which could drop the <USR>/context framing).
        effective_context = min(max_context_tokens, config.max_seq_len)
        self.prompt_builder = PromptBuilder(
            tokenizer=self.tokenizer,
            max_context_tokens=effective_context,
        )
        self.gen_config = gen_config if gen_config is not None else GenerationConfig()
        self.math_tool = math_tool
        self.stat_block_constraint = stat_block_constraint
        self.reranker = reranker
        self.rerank_candidates = rerank_candidates
        self.crag_filter = crag_filter
        self.corrective_retry = corrective_retry
        self.knn_lm = knn_lm
        # The context text the last ``respond()`` call put in the prompt
        # (after the budget trim), or "" when it injected none. Read by the
        # eval suite's grounding metrics (roadmap A8).
        self.last_context: str = ""

    @property
    def checkpoint_path(self) -> str:
        """Resolved path of the checkpoint this engine was loaded from."""
        return self._checkpoint_path

    def _math_context(self, query: str) -> list[QueryResult]:
        """If a math tool is attached and detects arithmetic in *query*,
        return a synthetic ``QueryResult`` carrying the computed result as
        its excerpt.  Returns an empty list when the tool is disabled or
        no math is found.
        """
        if self.math_tool is None:
            return []
        result = self.math_tool.run(query)
        if result is None:
            return []
        return [QueryResult(
            multi_token=(),
            next_token=None,
            score=1.0,
            source="math_tool",
            excerpt=f"[Math] {result}",
        )]

    def unload_lora(self) -> None:
        """Restore the model to clean base weights, removing any active LoRA adapter.

        No-op when no adapter is currently active.  After this call the model is
        in the same state as if it had been loaded from the checkpoint with no LoRA.
        """
        from grimoire_ai.llm.model.lora import LoRALinear
        if not any(isinstance(m, LoRALinear) for m in self.model.modules()):
            return
        # merge_and_unload() replaces LoRALinear modules with plain nn.Linear;
        # the computed merged weights are immediately overwritten by load_state_dict,
        # so we call it only for the module-structure restoration, not the merge math.
        self.model.merge_and_unload()
        ckpt = load_checkpoint(self._checkpoint_path)
        self.model.load_state_dict(ckpt["model"])
        self.model.to(self.device)
        self.model.eval()
        # Freeze all parameters; inference never needs gradients, and load_lora's
        # subsequent add_lora_adapters call correctly re-enables them for LoRA only.
        for param in self.model.parameters():
            param.requires_grad_(False)

    def load_lora(self, lora_path: str) -> None:
        """Load a LoRA adapter and apply it to the model.

        The adapter must have been trained on the same base checkpoint this
        engine was loaded from.  If the model already has adapters from a
        previous ``load_lora`` call, the base weights are restored from the
        original checkpoint before the new adapter is applied so that adapters
        compose correctly instead of stacking.

        Args:
            lora_path: Path to a ``.lora`` file written by ``save_lora``.
        """
        if self.quantized:
            raise RuntimeError(
                "LoRA adapters cannot be applied to a quantized engine. "
                "Load the engine without quantize=True before calling load_lora()."
            )

        from grimoire_ai.llm.model.lora import load_lora as _load_lora

        # Restore clean base weights so the new adapter applies on top of the correct base.
        self.unload_lora()

        _load_lora(self.model, lora_path)
        # LoRALinear creates lora_A / lora_B on CPU by default; move everything
        # to the engine's device so CUDA engines don't get a device mismatch.
        self.model.to(self.device)
        self.model.eval()

    # Widening factor for the corrective retry's candidate pool, relative
    # to the first attempt's own query_k -- wide enough to give CragFilter
    # a meaningfully different pool to classify, not just a couple more
    # candidates.
    _CORRECTIVE_RETRY_MULTIPLIER = 3

    def _retrieve_once(self, query: str, query_k: int) -> list:
        """First-stage retrieval + optional rerank + optional CRAG filter.

        Factored out of ``_retrieve()`` so the corrective retry (see
        ``corrective_retry``) can run this same retrieve-rerank-filter
        sequence a second time, at a wider ``query_k``, without
        duplicating it. Does not apply the top-1 ``retrieval_threshold``
        gate or the final ``top_k`` slice -- those only make sense once
        ``_retrieve()`` has decided which attempt's results to use.
        """
        results = self.corpus.query(query, top_k=query_k)
        if self.reranker is not None and results:
            results = self.reranker.rerank(query, results)
        if self.crag_filter is not None and results:
            results = self.crag_filter.filter(results)
        return results

    def _retrieve(self, query: str, top_k: int) -> list:
        """Query the corpus, optionally rerank/filter/retry, and apply the retrieval threshold router.

        Pipeline, in order:
        1. First-stage retrieval — ``self.rerank_candidates`` passages
           instead of just ``top_k`` when a reranker is attached (a
           cross-encoder can only promote a passage the first-stage
           retriever ranked outside the final cut if it's actually given a
           wider pool to work with).
        2. Reranking (``self.reranker``, if set) — rescores and reorders.
        3. CRAG per-passage classification (``self.crag_filter``, if set) —
           drops "Incorrect" passages and demotes "Ambiguous" ones (kept,
           reordered after every "Correct" passage) from whatever's left.
           Reads the post-rerank score when step 2 ran, the raw first-stage
           score otherwise.
        4. Corrective retry (``self.corrective_retry``, if set) — when
           nothing from steps 1-3 reached "Correct" confidence (see
           ``crag.py``'s ``has_confident_result``), repeats steps 1-3 once
           more with a ``_CORRECTIVE_RETRY_MULTIPLIER``x wider candidate
           pool. The retry's results replace the first attempt's only if
           the retry itself reached "Correct" confidence; otherwise the
           first attempt's results stand unchanged. At most one retry —
           never a loop.
        5. The existing top-1 ``retrieval_threshold`` gate, on whatever
           survived steps 3-4 — a single all-or-nothing check, distinct
           from step 3's per-passage filtering. Only ever indexes
           ``results[0]`` inside an ``if results`` guard, so an
           empty/CRAG-emptied list is handled the same way a naturally-
           empty ``corpus.query()`` result is today.
        6. Final ``top_k`` slice.

        Returns an empty list when no corpus is attached, when nothing
        survives steps 1-4, or when the top-1 gate (step 5) trips. In the
        last two cases the query is treated as pure-chat — context would
        not improve the answer and would only consume prompt budget.

        Args:
            query: Plain-text query string.
            top_k: Maximum number of passages to retrieve.

        Returns:
            A (possibly empty) list of ``QueryResult`` objects to inject.
        """
        if self.corpus is None:
            return []
        query_k = max(top_k, self.rerank_candidates) if self.reranker is not None else top_k
        results = self._retrieve_once(query, query_k)

        if (
            self.corrective_retry
            and self.crag_filter is not None
            and not has_confident_result(results, self.crag_filter)
        ):
            retry_k = query_k * self._CORRECTIVE_RETRY_MULTIPLIER
            retry_results = self._retrieve_once(query, retry_k)
            if has_confident_result(retry_results, self.crag_filter):
                results = retry_results

        if (
            results
            and self.retrieval_threshold is not None
            and results[0].score < self.retrieval_threshold
        ):
            return []
        return results[:top_k]

    def respond(
        self,
        query: str,
        top_k_corpus: int = 5,
        gen_config: Optional[GenerationConfig] = None,
        context_override: Optional[str] = None,
    ) -> str:
        """Generate a response to a user query.

        Pipeline:
        1. Query the corpus (if attached) for ``top_k_corpus`` results and
           apply the retrieval threshold router — context is only injected
           when the top match meets the threshold.
        2. Build the prompt token-id sequence via ``PromptBuilder``.
        3. Run autoregressive generation with ``generate()``.
        4. Decode the new tokens back to a string with the BPE tokenizer.

        Args:
            query: Plain-text user query.
            top_k_corpus: Number of corpus results to retrieve and inject as
                context.  Ignored when no corpus is attached.
            gen_config: Per-call generation config override.  Falls back to
                ``self.gen_config`` when ``None``.
            context_override: When set, skip retrieval and inject this text
                as the context instead; ``""`` injects none. For the eval
                suite's context modes (roadmap A8b: ``oracle`` gives the gold
                passage, ``no_ctx`` gives nothing). The math tool's context
                is unaffected. The prompt's budget trim still applies.

        Returns:
            The generated response as a plain-text string, with leading and
            trailing whitespace stripped.
        """
        cfg = gen_config if gen_config is not None else self.gen_config

        math_results = self._math_context(query)
        if context_override is None:
            retrieved = self._retrieve(query, top_k=top_k_corpus)
        elif context_override:
            retrieved = [QueryResult(
                multi_token=(), next_token=None, score=1.0, source="context_override",
                excerpt=context_override,
            )]
        else:
            retrieved = []
        results = math_results + retrieved

        prompt_ids = self.prompt_builder.build(query, results)
        ctx_ids = PromptBuilder.context_ids(prompt_ids)
        self.last_context = self.tokenizer.decode(ctx_ids) if ctx_ids else ""
        new_token_ids = generate(
            model=self.model,
            prompt_ids=prompt_ids,
            config=cfg,
            device=self.device,
            stat_block_constraint=self.stat_block_constraint,
            tokenizer=self.tokenizer,
            knn_lm=self.knn_lm,
        )

        response = self.tokenizer.decode(new_token_ids).strip()
        if self.math_tool is not None:
            response = self.math_tool.process_response(response)
        return response

    @torch.no_grad()
    def embed(self, texts: list[str], batch_size: int = 32) -> torch.Tensor:
        """Embed a list of texts into L2-normalized vectors via the model.

        Each text is BPE-encoded (with a leading ``<BOS>``), truncated to the
        model's sequence length, and padded within its batch. The transformer's
        ``embed`` method mean-pools the final hidden states; the result is then
        L2-normalized so that downstream cosine similarity is a plain dot
        product. This is the embedding backend used by ``SemanticRetriever``.

        Args:
            texts: Texts to embed. May be passages or queries.
            batch_size: Number of texts per forward pass.

        Returns:
            A float tensor of shape ``(len(texts), d_model)`` on CPU, with each
            row L2-normalized to unit length.
        """
        max_len = self.model.config.max_seq_len
        out: list[torch.Tensor] = []

        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            encoded = [[BOS_ID] + self.tokenizer.encode(t)[: max_len - 1] for t in batch]
            # Guard against an empty encode producing a zero-length row.
            encoded = [ids if ids else [BOS_ID] for ids in encoded]
            width = max(len(ids) for ids in encoded)

            input_ids = torch.full((len(batch), width), PAD_ID, dtype=torch.long)
            attention_mask = torch.zeros((len(batch), width), dtype=torch.long)
            for row, ids in enumerate(encoded):
                input_ids[row, : len(ids)] = torch.tensor(ids, dtype=torch.long)
                attention_mask[row, : len(ids)] = 1

            input_ids = input_ids.to(self.device)
            attention_mask = attention_mask.to(self.device)

            pooled = self.model.embed(input_ids, attention_mask=attention_mask)
            pooled = torch.nn.functional.normalize(pooled, p=2, dim=-1)
            out.append(pooled.float().cpu())

        return torch.cat(out, dim=0) if out else torch.empty(0)

    def build_semantic_corpus(
        self,
        documents: Iterable[Union[str, tuple[str, Optional[str]]]],
        chunk_chars: int = 400,
        batch_size: int = 32,
        attach: bool = True,
        stop_event: Optional[threading.Event] = None,
        on_progress: Optional[Callable[[str], None]] = None,
    ) -> SemanticRetriever:
        """Build a semantic retriever from documents and (optionally) attach it.

        This is the recommended way to grant the engine semantic (embedding
        cosine) retrieval instead of the lexical Jaccard ``GrimoireCorpus``.
        Because ``SemanticRetriever.query`` returns the same ``QueryResult``
        objects, attaching it replaces ``self.corpus`` with no other change to
        the ``respond`` / ``chat`` pipelines.

        Args:
            documents: Either raw text strings, or ``(text, source)`` tuples to
                record provenance.
            chunk_chars: Target passage size for chunking.
            batch_size: Embedding batch size.
            attach: When ``True`` (default), set ``self.corpus`` to the new
                retriever so subsequent ``respond``/``chat`` calls use it.
            stop_event: Forwarded to ``SemanticRetriever.index`` — when set,
                embedding stops before the next batch, leaving unembedded
                passages queued for a future ``index()`` call.
            on_progress: Forwarded to ``SemanticRetriever.index`` — periodic
                progress messages during embedding.

        Returns:
            The populated, indexed ``SemanticRetriever``.
        """
        retriever = SemanticRetriever(embed_fn=self.embed, chunk_chars=chunk_chars)
        for doc in documents:
            if isinstance(doc, tuple):
                text, source = doc
            else:
                text, source = doc, None
            retriever.add_text(text, source=source)
        retriever.index(batch_size=batch_size, stop_event=stop_event, on_progress=on_progress)

        if attach:
            self.corpus = retriever
        return retriever

    def chat(
        self,
        query: str,
        state: "ConversationState",  # noqa: F821 — imported below to avoid circularity
        top_k_corpus: int = 5,
        gen_config: Optional[GenerationConfig] = None,
    ) -> str:
        """Generate a response and record the turn in ``state``.

        Unlike ``respond()``, this method maintains conversational continuity:
        the full turn history stored in ``state`` is injected into every
        prompt, so the model can reference prior exchanges.

        Pipeline:
        1. Query the corpus (if attached) for ``top_k_corpus`` results.
        2. Encode the corpus results into context token ids.
        3. Call ``state.build_prompt_ids()`` to assemble the multi-turn prompt,
           fitting history and context within the model's sequence length.
        4. Run autoregressive generation.
        5. Decode the response and add the turn to ``state``.

        Args:
            query: Plain-text user query.
            state: ``ConversationState`` for the current session.  Modified
                in-place — the new turn is appended after generation.
            top_k_corpus: Number of corpus results to retrieve.  Ignored when
                no corpus is attached.
            gen_config: Per-call generation config override.

        Returns:
            The generated response as a plain-text string.
        """
        from grimoire_ai.state.conversation import ConversationState  # local import avoids circular dep

        cfg = gen_config if gen_config is not None else self.gen_config

        math_results = self._math_context(query)
        results = math_results + self._retrieve(query, top_k=top_k_corpus)
        context_ids = self.prompt_builder._encode_context(results) if results else []

        prompt_ids = state.build_prompt_ids(
            query=query,
            tokenizer=self.tokenizer,
            context_ids=context_ids or None,
            max_seq_len=self.model.config.max_seq_len,
        )

        new_token_ids = generate(
            model=self.model,
            prompt_ids=prompt_ids,
            config=cfg,
            device=self.device,
            stat_block_constraint=self.stat_block_constraint,
            tokenizer=self.tokenizer,
            knn_lm=self.knn_lm,
        )

        response = self.tokenizer.decode(new_token_ids).strip()
        if self.math_tool is not None:
            response = self.math_tool.process_response(response)
        state.add_turn(query, response)
        return response

    def chat_stream(
        self,
        query: str,
        state: "ConversationState",  # noqa: F821
        top_k_corpus: int = 5,
        gen_config: Optional[GenerationConfig] = None,
    ):
        """Like ``chat`` but yields the partial response string after each token.

        The final yield is the complete decoded response.  ``state`` is updated
        once generation is complete so callers see consistent state regardless
        of when they stop consuming the generator.
        """
        from grimoire_ai.state.conversation import ConversationState  # local import avoids circular dep

        cfg = gen_config if gen_config is not None else self.gen_config

        math_results = self._math_context(query)
        results = math_results + self._retrieve(query, top_k=top_k_corpus)
        context_ids = self.prompt_builder._encode_context(results) if results else []

        prompt_ids = state.build_prompt_ids(
            query=query,
            tokenizer=self.tokenizer,
            context_ids=context_ids or None,
            max_seq_len=self.model.config.max_seq_len,
        )

        generated_ids: list[int] = []
        # Incremental decoder: O(1) amortized per token instead of
        # re-decoding the whole generated_ids list from scratch on every
        # yield (still handles multi-byte BPE tokens correctly -- see
        # IncrementalDecoder's docstring for why splitting decode work
        # across calls like this is safe).
        decoder = self.tokenizer.incremental_decoder()
        committed = ""
        for token_id in generate_stream(
            model=self.model,
            prompt_ids=prompt_ids,
            config=cfg,
            device=self.device,
            stat_block_constraint=self.stat_block_constraint,
            tokenizer=self.tokenizer,
            knn_lm=self.knn_lm,
        ):
            generated_ids.append(token_id)
            committed += decoder.push(token_id)
            yield committed.strip()

        # push() deliberately withholds a trailing incomplete multi-byte
        # UTF-8 sequence until more tokens arrive to complete it (see
        # IncrementalDecoder) -- there's no next token after the last one,
        # so flush explicitly. Almost always a no-op (the common case has
        # nothing left buffered); only yields again on the rare generation
        # that happens to end mid-character, to preserve the invariant that
        # the last value this generator yields is always the complete
        # response, same as before this method used incremental decoding.
        tail = decoder.finish()
        if tail:
            committed += tail
            yield committed.strip()

        response = self.tokenizer.decode(generated_ids).strip()
        if self.math_tool is not None:
            response = self.math_tool.process_response(response)
        state.add_turn(query, response)
