"""Tests for the shared helpers behind the chat UI's load handlers.

``load_agent`` and ``load_engine`` need a live checkpoint, so (as elsewhere in
this test package) they are not exercised end to end. Instead these tests
cover the three helpers both handlers delegate to: optional add-on
attachment, and the external-encoder / model-embedding index caches, which
run against tiny real ``SemanticRetriever`` + ``RagIndex`` round-trips.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

gr = pytest.importorskip("gradio")

from grimoire_ai.ui.chat_parts import loading  # noqa: E402

_NO_ADDONS = dict(
    math_tool_enabled=False,
    stat_block_constraint_enabled=False,
    reranker="None",
    rerank_candidates=20,
    crag_enabled=False,
    crag_lower_threshold=0.3,
    crag_upper_threshold=0.7,
)


def _fake_engine(**extra):
    return SimpleNamespace(**{"tokenizer": object(), "device": "cpu", **extra})


# ---------------------------------------------------------------------------
# _attach_optional_components
# ---------------------------------------------------------------------------

def test_attach_nothing_selected_leaves_engine_untouched():
    engine = _fake_engine()
    assert loading._attach_optional_components(engine, **_NO_ADDONS) is None
    assert set(vars(engine)) == {"tokenizer", "device"}


def test_attach_math_tool():
    from grimoire_ai.tools.math_tool import MathTool

    engine = _fake_engine()
    assert loading._attach_optional_components(engine, **{**_NO_ADDONS, "math_tool_enabled": True}) is None
    assert isinstance(engine.math_tool, MathTool)


def test_attach_stat_block_constraint_uses_engine_tokenizer(monkeypatch):
    import grimoire_ai.llm.inference.constrained_decoding as cd

    monkeypatch.setattr(cd, "StatBlockConstraint", lambda tok: ("constraint", tok))
    engine = _fake_engine()
    loading._attach_optional_components(engine, **{**_NO_ADDONS, "stat_block_constraint_enabled": True})
    assert engine.stat_block_constraint == ("constraint", engine.tokenizer)


def test_attach_reranker_pinned_to_engine_device(monkeypatch):
    import grimoire_ai.llm.inference.reranker as rr

    seen = {}

    def fake_make(model_name, device=None):
        seen["model"], seen["device"] = model_name, device
        return lambda query, passages: [0.0] * len(passages)

    monkeypatch.setattr(rr, "make_cross_encoder_score_fn", fake_make)
    name = next(iter(rr.CROSS_ENCODER_MODELS))
    engine = _fake_engine(device="mps")
    error = loading._attach_optional_components(
        engine, **{**_NO_ADDONS, "reranker": name, "rerank_candidates": 35},
    )
    assert error is None
    assert seen == {"model": rr.CROSS_ENCODER_MODELS[name], "device": "mps"}
    assert isinstance(engine.reranker, rr.Reranker)
    assert engine.rerank_candidates == 35


def test_attach_reranker_missing_dependency_returns_error(monkeypatch):
    import grimoire_ai.llm.inference.reranker as rr

    def fake_make(model_name, device=None):
        raise ImportError("install the encoder extra")

    monkeypatch.setattr(rr, "make_cross_encoder_score_fn", fake_make)
    engine = _fake_engine()
    error = loading._attach_optional_components(
        engine, **{**_NO_ADDONS, "reranker": next(iter(rr.CROSS_ENCODER_MODELS))},
    )
    assert error == "install the encoder extra"
    assert not hasattr(engine, "reranker")


def test_attach_crag_filter_thresholds():
    engine = _fake_engine()
    loading._attach_optional_components(
        engine,
        **{**_NO_ADDONS, "crag_enabled": True, "crag_lower_threshold": 0.1, "crag_upper_threshold": 0.9},
    )
    assert (engine.crag_filter.lower_threshold, engine.crag_filter.upper_threshold) == (0.1, 0.9)


# ---------------------------------------------------------------------------
# Index cache helpers
# ---------------------------------------------------------------------------

class _CountingEmbed:
    """Keyword embedder that counts how many texts it has embedded."""

    def __init__(self):
        self.n_texts = 0

    def __call__(self, texts: list[str]):
        import torch

        self.n_texts += len(texts)
        rows = []
        for t in texts:
            low = t.lower()
            v = torch.tensor([1.0 if "grapple" in low else 0.0, 1.0 if "fire" in low else 0.0])
            rows.append(v if v.sum() else torch.ones(2))
        return torch.nn.functional.normalize(torch.stack(rows), p=2, dim=-1)


def _make_corpus(tmp_path):
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    doc = corpus_dir / "doc.txt"
    doc.write_text("A grappled creature is held fast.", encoding="utf-8")
    return corpus_dir, doc


def _documents(corpus_dir):
    return [(p.read_text(encoding="utf-8"), p.stem) for p in sorted(corpus_dir.glob("*.txt"))]


def test_external_index_built_then_reused_then_rebuilt_when_stale(tmp_path):
    corpus_dir, doc = _make_corpus(tmp_path)
    dirs = [str(corpus_dir)]
    embed = _CountingEmbed()

    first = loading._load_or_build_external_index(dirs, _documents(corpus_dir), "all-MiniLM-L6-v2", embed)
    assert first.size > 0
    built_count = embed.n_texts
    assert built_count > 0

    second = loading._load_or_build_external_index(dirs, _documents(corpus_dir), "all-MiniLM-L6-v2", embed)
    assert second.size == first.size
    assert embed.n_texts == built_count, "fresh cache must be loaded, not re-embedded"

    doc.write_text("The fireball ignites everything nearby.", encoding="utf-8")
    loading._load_or_build_external_index(dirs, _documents(corpus_dir), "all-MiniLM-L6-v2", embed)
    assert embed.n_texts > built_count, "changed corpus must trigger a rebuild"


class _FakeModelEngine:
    """Stands in for InferenceEngine: own embed fn + build_semantic_corpus."""

    def __init__(self):
        self.embed = _CountingEmbed()
        self.corpus = None
        self.builds = 0

    def build_semantic_corpus(self, documents):
        from grimoire_ai.llm.inference.semantic import SemanticRetriever

        self.builds += 1
        retriever = SemanticRetriever(embed_fn=self.embed)
        for text, source in documents:
            retriever.add_text(text, source=source)
        retriever.index()
        self.corpus = retriever
        return retriever


def test_model_index_built_then_reused_and_keyed_on_lora(tmp_path):
    corpus_dir, _ = _make_corpus(tmp_path)
    dirs = [str(corpus_dir)]
    ckpt = tmp_path / "model.pt"
    ckpt.write_bytes(b"weights-v1")
    lora = tmp_path / "agent.lora"
    lora.write_bytes(b"adapter")

    engine = _FakeModelEngine()
    built = loading._load_or_build_model_index(engine, dirs, _documents(corpus_dir), str(ckpt), "")
    assert engine.builds == 1
    assert engine.corpus is built and built.size > 0

    engine2 = _FakeModelEngine()
    loaded = loading._load_or_build_model_index(engine2, dirs, _documents(corpus_dir), str(ckpt), "")
    assert engine2.builds == 0, "fresh cache must be loaded, not re-embedded"
    assert engine2.corpus is loaded and loaded.size == built.size

    engine3 = _FakeModelEngine()
    loading._load_or_build_model_index(engine3, dirs, _documents(corpus_dir), str(ckpt), str(lora))
    assert engine3.builds == 1, "adding a LoRA adapter must invalidate the cached index"
