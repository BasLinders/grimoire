"""The chat app runs an agent with the settings ``agents.json`` gives it.

Covers the two places the chat UI used to depart from the agent:
generation (each turn's ``GenerationConfig`` now starts from the engine's
own, so ``repetition_penalty`` and the loop-guard settings carry over) and
retrieval (``load_agent`` indexes only the agent's ``corpus_include`` files
and keeps an ``fts5`` backend). No live checkpoint: engines are fakes.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

gr = pytest.importorskip("gradio")

from grimoire_ai.agents.registry import AgentRegistry  # noqa: E402
from grimoire_ai.agents.router import MultiAgentEngine  # noqa: E402
from grimoire_ai.llm.inference.sampler import GenerationConfig  # noqa: E402
from grimoire_ai.ui.chat_parts import conversation, loading  # noqa: E402

_SAGA_GEN = dict(
    max_new_tokens=256, temperature=0.8, top_k=50, top_p=0.9,
    repetition_penalty=1.3, loop_guard_max_repeats=3,
    loop_guard_max_period=16, loop_guard_template_match_ratio=0.6,
)
_SLIDERS = dict(temperature=0.5, top_k=20, top_p=0.8, max_new_tokens=300, adaptive_temperature=False)


# ---------------------------------------------------------------------------
# Generation settings
# ---------------------------------------------------------------------------

def test_turn_config_keeps_agent_settings_the_sidebar_does_not_control():
    cfg = conversation._turn_gen_config(GenerationConfig(**_SAGA_GEN), **_SLIDERS, loop_guard_enabled=True)
    assert cfg.repetition_penalty == 1.3
    assert (cfg.loop_guard_max_repeats, cfg.loop_guard_max_period) == (3, 16)
    assert cfg.loop_guard_template_match_ratio == 0.6
    assert (cfg.temperature, cfg.top_k, cfg.top_p, cfg.max_new_tokens) == (0.5, 20, 0.8, 300)


def test_turn_config_loop_guard_checkbox_off_disables_it():
    cfg = conversation._turn_gen_config(GenerationConfig(**_SAGA_GEN), **_SLIDERS, loop_guard_enabled=False)
    assert cfg.loop_guard_max_repeats == 0
    assert cfg.repetition_penalty == 1.3


def test_turn_config_without_engine_config_uses_defaults():
    cfg = conversation._turn_gen_config(None, **_SLIDERS, loop_guard_enabled=True)
    default = GenerationConfig()
    assert cfg.repetition_penalty == default.repetition_penalty
    assert cfg.loop_guard_max_repeats == 3
    assert cfg.loop_guard_max_period == default.loop_guard_max_period


def test_chat_passes_engine_based_config_to_generation():
    seen = {}

    class _Engine:
        gen_config = GenerationConfig(**_SAGA_GEN)

        def chat_stream(self, query, state, gen_config=None):
            seen["cfg"] = gen_config
            yield "ok"

    list(conversation.chat("Tell me about grappling in some detail please, thanks a lot", _Engine(), None,
                           0.8, 50, 0.9, 256, False, True))
    assert seen["cfg"].repetition_penalty == 1.3
    assert seen["cfg"].loop_guard_max_period == 16


def test_multi_agent_engine_exposes_shared_engine_config():
    inner = SimpleNamespace(gen_config=GenerationConfig(**_SAGA_GEN))
    engine = MultiAgentEngine(engine=inner, router=None, lora_paths={}, corpora={}, default_key="saga")
    assert engine.gen_config is inner.gen_config


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------

def _registry_file(tmp_path, **entry):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "srd_combat.txt").write_text("A grappled creature has speed zero.", encoding="utf-8")
    (corpus / "gutenberg_novel.txt").write_text("It was a dark and stormy night.", encoding="utf-8")
    path = tmp_path / "agents.json"
    path.write_text(json.dumps({"saga": {
        "display_name": "Saga", "checkpoint": "model.pt", "vocab": "bpe.json",
        "corpus_dirs": ["corpus/"], "gen_config": _SAGA_GEN, **entry,
    }}), encoding="utf-8")
    return path


@pytest.fixture
def fake_load(monkeypatch):
    """Stub out checkpoint loading and index building; record what gets indexed."""
    calls = {}
    sentinel = object()

    def build_engine(self, key, quantize=False, checkpoint=None):
        return SimpleNamespace(corpus=sentinel, retrieval_threshold=None, tokenizer=object(), device="cpu")

    def build_model_index(engine, corpus_dirs, documents, checkpoint, lora_path, index_key=""):
        calls["sources"] = sorted(source for _, source in documents)
        calls["index_key"] = index_key
        engine.corpus = "semantic"

    monkeypatch.setattr(AgentRegistry, "build_engine", build_engine)
    monkeypatch.setattr(loading, "_load_or_build_model_index", build_model_index)
    return calls, sentinel


def test_semantic_agent_index_honors_corpus_include(tmp_path, monkeypatch, fake_load):
    calls, _ = fake_load
    monkeypatch.setattr(loading, "_AGENTS_JSON", str(_registry_file(tmp_path, corpus_include=["srd_*.txt"])))
    engine, _, status, _, _ = loading.load_agent("Saga", encoder="Model (decoder embeddings)")
    assert calls["sources"] == ["srd_combat"]
    assert calls["index_key"], "a filtered file set needs its own index directory"
    assert engine.corpus == "semantic"


def test_semantic_agent_index_without_filter_uses_every_file(tmp_path, monkeypatch, fake_load):
    calls, _ = fake_load
    monkeypatch.setattr(loading, "_AGENTS_JSON", str(_registry_file(tmp_path)))
    loading.load_agent("Saga", encoder="Model (decoder embeddings)")
    assert calls["sources"] == ["gutenberg_novel", "srd_combat"]
    assert calls["index_key"] == ""


def test_fts5_agent_keeps_its_backend(tmp_path, monkeypatch, fake_load):
    calls, sentinel = fake_load
    monkeypatch.setattr(loading, "_AGENTS_JSON", str(_registry_file(
        tmp_path, corpus_include=["srd_*.txt"], retrieval={"backend": "fts5"},
    )))
    engine, _, status, _, _ = loading.load_agent("Saga", encoder="Model (decoder embeddings)")
    assert "sources" not in calls
    assert engine.corpus is sentinel
    assert "fts5" in status


def test_preview_turns_loop_guard_on_for_agent_that_uses_it(tmp_path, monkeypatch):
    monkeypatch.setattr(loading, "_AGENTS_JSON", str(_registry_file(tmp_path)))
    updates = loading._preview_agent_config("Saga")
    assert updates[-1]["value"] is True
    assert len(updates) == len(loading._preview_agent_config("Auto-route"))
