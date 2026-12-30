"""Unit tests for AgentRegistry."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest

from grimoire_ai.agents.registry import AgentConfig, AgentRegistry


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _write_registry(tmp_path, data: dict) -> str:
    p = tmp_path / "agents.json"
    p.write_text(json.dumps(data), encoding="utf-8")
    return str(p)


MINIMAL = {
    "saga": {
        "display_name": "Saga",
        "description": "D&D assistant.",
        "checkpoint": "ckpt/saga.pt",
        "vocab": "data/bpe.json",
        "corpus_dirs": [],
        "gen_config": {"max_new_tokens": 128, "temperature": 0.8},
    }
}

TWO_AGENTS = {
    **MINIMAL,
    "oracle": {
        "display_name": "Oracle",
        "description": "General assistant.",
        "checkpoint": "ckpt/oracle.pt",
        "vocab": "data/bpe.json",
    },
}


# ---------------------------------------------------------------------------
# Loading and validation
# ---------------------------------------------------------------------------

def test_registry_loads_valid_file(tmp_path):
    path = _write_registry(tmp_path, MINIMAL)
    reg = AgentRegistry(path)
    assert "saga" in reg.keys()


def test_registry_raises_for_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        AgentRegistry(str(tmp_path / "no_such_file.json"))


def test_registry_raises_for_invalid_json(tmp_path):
    bad = tmp_path / "agents.json"
    bad.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid JSON"):
        AgentRegistry(str(bad))


def test_registry_raises_for_missing_required_field(tmp_path):
    data = {"broken": {"display_name": "Broken"}}  # missing checkpoint and vocab
    path = _write_registry(tmp_path, data)
    with pytest.raises(ValueError, match="missing required field"):
        AgentRegistry(path)


# ---------------------------------------------------------------------------
# Querying
# ---------------------------------------------------------------------------

def test_keys_returns_all_agent_keys(tmp_path):
    path = _write_registry(tmp_path, TWO_AGENTS)
    reg = AgentRegistry(path)
    assert set(reg.keys()) == {"saga", "oracle"}


def test_display_names_order_matches_json(tmp_path):
    path = _write_registry(tmp_path, TWO_AGENTS)
    reg = AgentRegistry(path)
    assert reg.display_names() == ["Saga", "Oracle"]


def test_get_returns_correct_config(tmp_path):
    path = _write_registry(tmp_path, MINIMAL)
    reg = AgentRegistry(path)
    cfg = reg.get("saga")
    assert isinstance(cfg, AgentConfig)
    assert cfg.key == "saga"
    assert cfg.display_name == "Saga"
    assert cfg.description == "D&D assistant."


def test_get_raises_for_unknown_key(tmp_path):
    path = _write_registry(tmp_path, MINIMAL)
    reg = AgentRegistry(path)
    with pytest.raises(KeyError):
        reg.get("nonexistent")


def test_get_by_display_name(tmp_path):
    path = _write_registry(tmp_path, TWO_AGENTS)
    reg = AgentRegistry(path)
    cfg = reg.get_by_display_name("Oracle")
    assert cfg.key == "oracle"


def test_get_by_display_name_raises_for_unknown(tmp_path):
    path = _write_registry(tmp_path, MINIMAL)
    reg = AgentRegistry(path)
    with pytest.raises(KeyError):
        reg.get_by_display_name("Nonexistent")


# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

def test_corpus_dirs_defaults_to_empty(tmp_path):
    data = {
        "minimal": {
            "display_name": "Minimal",
            "checkpoint": "ckpt/m.pt",
            "vocab": "data/bpe.json",
        }
    }
    path = _write_registry(tmp_path, data)
    cfg = AgentRegistry(path).get("minimal")
    assert cfg.corpus_dirs == []


def test_gen_config_defaults_to_empty(tmp_path):
    data = {
        "minimal": {
            "display_name": "Minimal",
            "checkpoint": "ckpt/m.pt",
            "vocab": "data/bpe.json",
        }
    }
    path = _write_registry(tmp_path, data)
    cfg = AgentRegistry(path).get("minimal")
    assert cfg.gen_config == {}


def test_description_defaults_to_empty_string(tmp_path):
    data = {
        "nodesc": {
            "display_name": "NoDesc",
            "checkpoint": "ckpt/n.pt",
            "vocab": "data/bpe.json",
        }
    }
    path = _write_registry(tmp_path, data)
    cfg = AgentRegistry(path).get("nodesc")
    assert cfg.description == ""


# ---------------------------------------------------------------------------
# Path resolution
# ---------------------------------------------------------------------------

def test_paths_are_resolved_relative_to_json_file(tmp_path):
    path = _write_registry(tmp_path, MINIMAL)
    reg = AgentRegistry(path)
    cfg = reg.get("saga")
    # _resolve is internal but we can verify checkpoint path is absolute
    resolved = reg._resolve(cfg.checkpoint)
    assert resolved.is_absolute()
    assert str(tmp_path) in str(resolved)


# ---------------------------------------------------------------------------
# CRAG / corrective_retry config
# ---------------------------------------------------------------------------

def test_crag_fields_default_to_disabled(tmp_path):
    path = _write_registry(tmp_path, MINIMAL)
    cfg = AgentRegistry(path).get("saga")
    assert cfg.crag is False
    assert cfg.crag_lower_threshold is None
    assert cfg.crag_upper_threshold is None
    assert cfg.corrective_retry is False


def test_crag_fields_load_when_present(tmp_path):
    data = {
        "saga": {
            **MINIMAL["saga"],
            "crag": True,
            "crag_lower_threshold": 0.2,
            "crag_upper_threshold": 0.6,
            "corrective_retry": True,
        }
    }
    path = _write_registry(tmp_path, data)
    cfg = AgentRegistry(path).get("saga")
    assert cfg.crag is True
    assert cfg.crag_lower_threshold == 0.2
    assert cfg.crag_upper_threshold == 0.6
    assert cfg.corrective_retry is True


def test_corrective_retry_without_crag_raises(tmp_path):
    data = {"saga": {**MINIMAL["saga"], "corrective_retry": True}}  # crag left at default False
    path = _write_registry(tmp_path, data)
    with pytest.raises(ValueError, match="corrective_retry"):
        AgentRegistry(path)


def test_build_engine_passes_crag_filter_and_corrective_retry(tmp_path):
    """build_engine() must construct a CragFilter from the config's
    thresholds and pass it through to InferenceEngine, along with
    corrective_retry -- the actual wiring point, not just config parsing."""
    ckpt = tmp_path / "ckpt.pt"
    ckpt.write_text("not a real checkpoint -- InferenceEngine is mocked below")
    data = {
        "saga": {
            "display_name": "Saga",
            "checkpoint": ckpt.name,
            "vocab": "bpe.json",
            "crag": True,
            "crag_lower_threshold": 0.25,
            "crag_upper_threshold": 0.65,
            "corrective_retry": True,
        }
    }
    path = _write_registry(tmp_path, data)
    reg = AgentRegistry(path)

    with patch("grimoire_ai.llm.inference.engine.InferenceEngine") as mock_engine_cls:
        mock_engine_cls.return_value = MagicMock()
        reg.build_engine("saga")

    _, kwargs = mock_engine_cls.call_args
    assert kwargs["corrective_retry"] is True
    assert kwargs["crag_filter"] is not None
    assert kwargs["crag_filter"].lower_threshold == 0.25
    assert kwargs["crag_filter"].upper_threshold == 0.65


def test_build_engine_crag_filter_none_when_crag_disabled(tmp_path):
    ckpt = tmp_path / "ckpt.pt"
    ckpt.write_text("not a real checkpoint -- InferenceEngine is mocked below")
    data = {"saga": {"display_name": "Saga", "checkpoint": ckpt.name, "vocab": "bpe.json"}}
    path = _write_registry(tmp_path, data)
    reg = AgentRegistry(path)

    with patch("grimoire_ai.llm.inference.engine.InferenceEngine") as mock_engine_cls:
        mock_engine_cls.return_value = MagicMock()
        reg.build_engine("saga")

    _, kwargs = mock_engine_cls.call_args
    assert kwargs["crag_filter"] is None
    assert kwargs["corrective_retry"] is False


# ---------------------------------------------------------------------------
# corpus_include and the lexical cache
# ---------------------------------------------------------------------------

def _corpus_registry(tmp_path, include=None) -> AgentRegistry:
    corpus = tmp_path / "corpus"
    corpus.mkdir(exist_ok=True)
    for name, text in {
        "srd_combat.txt": "A grappled creature has its speed reduced to zero.",
        "SRD_spells.txt": "Fireball calls for a Dexterity saving throw.",
        "gutenberg_1_book.txt": "Once upon a time there was a grappled dragon.",
        "notes.md": "not a corpus file",
    }.items():
        (corpus / name).write_text(text, encoding="utf-8")
    entry = {**MINIMAL["saga"], "corpus_dirs": ["corpus/"]}
    if include is not None:
        entry["corpus_include"] = include
    return AgentRegistry(_write_registry(tmp_path, {"saga": entry}))


def test_corpus_include_defaults_to_every_txt_file(tmp_path):
    reg = _corpus_registry(tmp_path)
    assert reg.get("saga").corpus_include == []
    assert len(reg.corpus_files("saga")) == 3


def test_corpus_include_filters_by_name_case_insensitively(tmp_path):
    reg = _corpus_registry(tmp_path, include=["srd_*.txt"])
    assert sorted(p.name for p in reg.corpus_files("saga")) == ["SRD_spells.txt", "srd_combat.txt"]


@pytest.mark.parametrize("bad", ["srd_*.txt", [""], [3]])
def test_corpus_include_must_be_a_list_of_patterns(tmp_path, bad):
    with pytest.raises(ValueError, match="corpus_include"):
        _corpus_registry(tmp_path, include=bad)


def test_lexical_cache_is_per_file_set(tmp_path):
    """A narrower file set must not load the cache of a wider one (same directory)."""
    wide = _corpus_registry(tmp_path)
    cfg = wide.get("saga")
    wide_corpus = wide._scan_corpus_dirs(cfg.corpus_dirs, cfg.corpus_include)
    assert any("gutenberg" in (r.source or "") for r in wide_corpus.query("grappled", top_k=5))

    narrow = _corpus_registry(tmp_path, include=["srd_*.txt"])
    ncfg = narrow.get("saga")
    narrow_corpus = narrow._scan_corpus_dirs(ncfg.corpus_dirs, ncfg.corpus_include)
    assert not any("gutenberg" in (r.source or "") for r in narrow_corpus.query("grappled", top_k=5))

    caches = sorted(p.name for p in (tmp_path / "corpus" / ".cache").glob("lexical-*.pkl"))
    assert len(caches) == 2
    assert wide._cache_path(wide.corpus_files("saga")).name in caches


def test_router_uses_the_filtered_corpus(tmp_path):
    reg = _corpus_registry(tmp_path, include=["srd_*.txt"])
    router = reg.build_router()
    sources = {r.source for r in router._corpora["saga"].query("dragon grappled", top_k=5)}
    assert sources and all(s.lower().startswith("srd_") for s in sources)


# ---------------------------------------------------------------------------
# retrieval.backend
# ---------------------------------------------------------------------------

def _backend_registry(tmp_path, retrieval) -> AgentRegistry:
    reg = _corpus_registry(tmp_path, include=["srd_*.txt"])
    data = json.loads(reg._path.read_text(encoding="utf-8"))
    data["saga"]["retrieval"] = retrieval
    return AgentRegistry(_write_registry(tmp_path, data))


def test_retrieval_backend_defaults_to_lexical(tmp_path):
    assert _corpus_registry(tmp_path).get("saga").retrieval_backend == "lexical"


def test_fts5_backend_builds_an_fts_corpus_of_the_filtered_files(tmp_path):
    from grimoire_ai.corpus.fts import FtsCorpus

    reg = _backend_registry(tmp_path, {"backend": "fts5"})
    corpus = reg._agent_corpus(reg.get("saga"))
    try:
        assert isinstance(corpus, FtsCorpus)
        assert corpus.path.name.startswith("fts-") and corpus.path.suffix == ".sqlite"
        sources = {r.source for r in corpus.query("grappled dragon", top_k=5)}
        assert sources == {"srd_combat"}
    finally:
        corpus.close()


def test_router_uses_the_agents_backend(tmp_path):
    from grimoire_ai.corpus.fts import FtsCorpus

    router = _backend_registry(tmp_path, {"backend": "fts5"}).build_router()
    corpus = router._corpora["saga"]
    try:
        assert isinstance(corpus, FtsCorpus)
    finally:
        corpus.close()


@pytest.mark.parametrize("bad, match", [
    ({"backend": "bm25"}, "retrieval.backend"),
    ({"backend": "fts5", "rank": "bm25"}, "unknown retrieval setting"),
    ({"backend": "fts5", "tiers": []}, "non-empty list"),
    ({"backend": "lexical", "tiers": [{"name": "rules", "include": ["*"]}]}, "needs \"backend\": \"fts5\""),
    ({"backend": "fts5", "tiers": [{"name": "rules", "include": ["*"], "fallback_below": 3}]}, "always searched"),
    ({"backend": "fts5", "tiers": [{"name": "rules", "include": ["*"]}, {"name": "forum", "include": ["*"]}]},
     "numeric 'fallback_below'"),
    ({"backend": "fts5", "tiers": [{"name": "rules", "include": ["*"]},
                                   {"name": "rules", "include": ["*"], "fallback_below": 1}]}, "used twice"),
    ({"backend": "fts5", "tiers": [{"name": "rules", "include": []}]}, "'include' must be"),
    ({"backend": "fts5", "tiers": [{"name": "rules", "include": ["*"], "weight": 2}]}, "unknown setting"),
    ("fts5", "retrieval must be an object"),
])
def test_retrieval_block_is_validated(tmp_path, bad, match):
    with pytest.raises(ValueError, match=match):
        _backend_registry(tmp_path, bad)


# ---------------------------------------------------------------------------
# retrieval.tiers
# ---------------------------------------------------------------------------

def _tiered_registry(tmp_path, tiers, include=None) -> AgentRegistry:
    reg = _corpus_registry(tmp_path, include=include)
    data = json.loads(reg._path.read_text(encoding="utf-8"))
    data["saga"]["retrieval"] = {"backend": "fts5", "tiers": tiers}
    return AgentRegistry(_write_registry(tmp_path, data))


_TIERS = [
    {"name": "rules", "include": ["srd_*.txt"]},
    {"name": "books", "include": ["gutenberg_*.txt"], "fallback_below": 1000.0},
]


def test_tiers_are_parsed_in_order(tmp_path):
    tiers = _tiered_registry(tmp_path, _TIERS).get("saga").retrieval_tiers
    assert [(t.name, t.fallback_below) for t in tiers] == [("rules", None), ("books", 1000.0)]


def test_files_in_no_tier_are_not_indexed(tmp_path):
    reg = _tiered_registry(tmp_path, _TIERS[:1])
    names = sorted(p.name.lower() for p in reg.corpus_files("saga"))
    assert names and all(n.startswith("srd_") for n in names)


def test_file_goes_to_the_first_matching_tier(tmp_path):
    reg = _tiered_registry(tmp_path, [
        {"name": "rules", "include": ["srd_*.txt"]},
        {"name": "all", "include": ["*.txt"], "fallback_below": 5.0},
    ])
    files, tiers = reg._tiered_files(reg.get("saga"))
    by_name = {f.name.lower(): t for f, t in zip(files, tiers)}
    assert all(t == "rules" for n, t in by_name.items() if n.startswith("srd_"))
    assert any(t == "all" for t in by_name.values())


def test_tiers_apply_after_corpus_include(tmp_path):
    reg = _tiered_registry(tmp_path, [{"name": "all", "include": ["*.txt"]}], include=["srd_*.txt"])
    assert all(p.name.lower().startswith("srd_") for p in reg.corpus_files("saga"))


def test_tiered_fts_corpus_falls_back_and_has_its_own_cache(tmp_path):
    from grimoire_ai.corpus.fts import FtsCorpus

    reg = _corpus_registry(tmp_path)  # the same three files, without tiers
    data = json.loads(reg._path.read_text(encoding="utf-8"))
    data["saga"]["retrieval"] = {"backend": "fts5"}
    untiered = AgentRegistry(_write_registry(tmp_path, data))
    plain = untiered._agent_corpus(untiered.get("saga"))
    plain.close()

    reg = _tiered_registry(tmp_path, _TIERS)
    corpus = reg._agent_corpus(reg.get("saga"))
    try:
        assert isinstance(corpus, FtsCorpus)
        assert [t.name for t in corpus.tiers] == ["rules", "books"]
        assert corpus.path != plain.path
        # fallback_below is far above any real score, so the books tier is always searched
        # and its results come first.
        results = corpus.query("dragon grappled", top_k=10)
        assert results and results[0].source.lower().startswith("gutenberg")
        assert {r.source.lower()[:4] for r in results} == {"gute", "srd_"}
    finally:
        corpus.close()
