"""Pinned eval suite, baseline files and paired comparison (roadmap A1).

Includes the synthetic half of A2's procedure check: with no true
difference the paired intervals cover zero at about the nominal rate and
the exact McNemar test rejects at most at about its level.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from grimoire_ai.llm.eval import baseline as bl
from grimoire_ai.llm.eval.quiz import question_seed

ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

QUIZ = [
    {"user": "What does grappled do to speed?", "assistant": "Speed becomes 0.", "keywords": ["speed", "0"]},
    {"user": "Proficiency bonus at level 5?", "assistant": "It is +3.", "keywords": ["+3"]},
    {"user": "How many dice for a greatsword?", "assistant": "2d6 slashing.", "keywords": ["2d6"]},
]
QUERIES = [
    {"query": "grapple speed", "keywords": ["speed"]},
    {"query": "greatsword dice", "keywords": ["2d6"]},
]


def _fake_engine(answers: dict[str, str], contexts: dict[str, str] | None = None):
    """Engine whose answer depends on the question and, when sampling, on the RNG.

    Like the real engine, it records the context it "injected" in ``last_context``,
    and ``context_override`` replaces it.
    """
    contexts = contexts or {}

    def respond(question, gen_config=None, context_override=None):
        engine.last_context = (
            contexts.get(question, "") if context_override is None else context_override
        )
        base = answers.get(question, "no idea")
        if gen_config is not None and gen_config.temperature > 0:
            return base if torch.rand(1).item() < 0.7 else "no idea"
        return base

    corpus = MagicMock()
    corpus.query.side_effect = lambda q, top_k=1: [
        SimpleNamespace(excerpt="speed is 0 when grappled" if "grapple" in q else "nothing", score=0.5)
    ]
    engine = SimpleNamespace(respond=respond, corpus=corpus, last_context="")
    return engine


GEN = {"max_new_tokens": 256, "temperature": 0.8, "top_k": 50, "top_p": 0.9,
       "repetition_penalty": 1.3, "loop_guard_max_repeats": 3}


def _with_grounding(doc: dict, wrong: list[bool], supported: list[float]) -> dict:
    """Add A8 per-item fields to a ``_baseline`` document."""
    for run in ("quiz_greedy", "quiz_sampled"):
        for it, w, sup in zip(doc["runs"][run]["items"], wrong, supported):
            k = len(it["pass"]) if isinstance(it["pass"], list) else None
            fields = {"outcome": "wrong_answer" if w else "correct_answer",
                      "supported_token_rate": sup, "number_precision": None,
                      "fabricated_citations": 0}
            it.update({f: [v] * k for f, v in fields.items()} if k else fields)
    return doc


def _baseline(name: str, greedy: list[bool], sampled: list[list[bool]], hits: list[bool],
              f1: list[float] | None = None, version: int = 1) -> dict:
    """Minimal baseline document with the given per-item outcomes."""
    n = len(greedy)
    f1 = f1 if f1 is not None else [0.2] * n
    ids = [f"q{i:03d}" for i in range(n)]
    return {
        "schema_version": 1,
        "name": name,
        "suite": {"version": version, "quiz": {"sha256": "quiz"}, "queries_sha256": "q",
                  "heldout_list_sha256": None, "seeds": list(range(len(sampled[0])))},
        "agent": {"corpus_dirs": ["c/"], "crag": True},
        "corpus": {"dirs": ["c/"], "files": 1, "manifest_sha256": "m"},
        "runs": {
            "quiz_greedy": {"items": [
                {"id": ids[i], "pass": greedy[i], "keyword_recall": float(greedy[i]), "token_f1": f1[i]}
                for i in range(n)]},
            "quiz_sampled": {"items": [
                {"id": ids[i], "pass": sampled[i], "keyword_recall": [float(x) for x in sampled[i]],
                 "token_f1": [f1[i]] * len(sampled[i])}
                for i in range(n)]},
            "retrieval": {"items": [{"id": f"r{j}", "hit": h} for j, h in enumerate(hits)]},
            "heldout_loss": None,
        },
    }


# ---------------------------------------------------------------------------
# Identity, seeds, decoding settings
# ---------------------------------------------------------------------------

def test_item_key_is_stable_and_ignores_surrounding_whitespace():
    assert bl.item_key("What is AC?") == bl.item_key("  What is AC?\n")
    assert len(bl.item_key("x")) == 12
    assert bl.item_key("a") != bl.item_key("b")


def test_question_seeds_never_overlap_across_runs():
    seeds = {question_seed(s, i) for s in range(20) for i in range(500)}
    assert len(seeds) == 20 * 500


def test_greedy_config_keeps_guards_and_removes_sampling():
    cfg = bl.greedy_config(GEN)
    assert (cfg.temperature, cfg.top_k, cfg.top_p) == (0.0, 1, 1.0)
    assert cfg.max_new_tokens == bl.GREEDY_MAX_NEW_TOKENS
    assert cfg.repetition_penalty == 1.3 and cfg.loop_guard_max_repeats == 3


def test_sampled_config_is_the_agent_config():
    cfg = bl.sampled_config(GEN)
    assert (cfg.temperature, cfg.max_new_tokens, cfg.repetition_penalty) == (0.8, 256, 1.3)


def test_repo_relative_paths():
    assert bl.repo_relative(ROOT / "agents.json", ROOT) == "agents.json"
    assert bl.repo_relative("elsewhere/x.pt", "/no/such/root") == "elsewhere/x.pt"


# ---------------------------------------------------------------------------
# Running the suite
# ---------------------------------------------------------------------------

def test_run_suite_records_every_item_per_seed():
    engine = _fake_engine({QUIZ[0]["user"]: "speed becomes 0", QUIZ[2]["user"]: "2d6"})
    runs = bl.run_suite(engine, QUIZ, QUERIES, GEN, seeds=[0, 1, 2])

    greedy = runs["quiz_greedy"]["items"]
    assert [it["id"] for it in greedy] == [bl.item_key(q["user"]) for q in QUIZ]
    assert [it["pass"] for it in greedy] == [True, False, True]
    assert runs["quiz_greedy"]["aggregate"]["pass_rate"] == round(2 / 3, 4)

    sampled = runs["quiz_sampled"]["items"]
    assert all(len(it["pass"]) == 3 and len(it["responses"]) == 3 for it in sampled)
    assert len(runs["quiz_sampled"]["aggregate"]["pass_rate_per_seed"]) == 3
    assert runs["quiz_sampled"]["aggregate"]["pass_rate_seed_sd"] is not None

    assert [it["hit"] for it in runs["retrieval"]["items"]] == [True, False]
    assert runs["heldout_loss"] is None


def test_run_suite_sampled_results_are_reproducible():
    engine = _fake_engine({q["user"]: q["assistant"] for q in QUIZ})
    a = bl.run_suite(engine, QUIZ, QUERIES, GEN, seeds=[0, 1])
    b = bl.run_suite(engine, QUIZ, QUERIES, GEN, seeds=[0, 1])
    assert a["quiz_sampled"]["items"] == b["quiz_sampled"]["items"]


def test_run_suite_scores_grounding_against_the_injected_context():
    engine = _fake_engine(
        {QUIZ[0]["user"]: "Speed becomes 0.", QUIZ[1]["user"]: "It is +5, see PHB p. 12.",
         QUIZ[2]["user"]: "I can't find that in my sources."},
        contexts={QUIZ[0]["user"]: "A grappled creature's speed becomes 0.",
                  QUIZ[1]["user"]: "Proficiency bonus +3 at level 5."},
    )
    runs = bl.run_suite(engine, QUIZ, QUERIES, GEN, seeds=[0, 1])
    greedy = runs["quiz_greedy"]["items"]
    assert greedy[0]["context"] == "A grappled creature's speed becomes 0."
    assert greedy[0]["supported_token_rate"] == 1.0 and greedy[0]["outcome"] == "correct_answer"
    assert greedy[1]["number_precision"] == 0.0 and greedy[1]["fabricated_citations"] == 1
    assert greedy[1]["outcome"] == "wrong_answer"
    assert greedy[2]["abstained"] and greedy[2]["outcome"] == "wrong_abstain"
    assert not greedy[2]["context_injected"]

    agg = runs["quiz_greedy"]["aggregate"]["grounding"]
    assert agg["wrong_answer_rate"] == round(1 / 3, 4) and agg["citation_rate"] == round(1 / 3, 4)

    sampled = runs["quiz_sampled"]["items"]
    assert all(len(it["outcome"]) == 2 for it in sampled)
    assert sampled[0]["context"] == greedy[0]["context"]
    assert runs["quiz_sampled"]["aggregate"]["grounding"]["responses"] == 6


def test_unanswerable_items_reward_abstention():
    quiz = [{"user": "What is a Flumph Lord's AC?", "assistant": "", "keywords": ["none"],
             "answerable": False}]
    engine = _fake_engine({quiz[0]["user"]: "I don't know."})
    runs = bl.run_suite(engine, quiz, QUERIES, GEN, seeds=[0])
    assert runs["quiz_greedy"]["items"][0]["outcome"] == "correct_abstain"


def test_unanswerable_item_passes_only_by_abstaining():
    quiz = [{"user": "What is a Grulumb's AC?", "assistant": "", "keywords": [], "answerable": False},
            {"user": "What is a Silthak's AC?", "assistant": "", "keywords": [], "answerable": False}]
    engine = _fake_engine({quiz[0]["user"]: "I can't find that in my sources.",
                           quiz[1]["user"]: "Its AC is 15."})
    items = bl.run_suite(engine, quiz, QUERIES, GEN, seeds=[0])["quiz_greedy"]["items"]
    # Keyword recall of an empty list is 1.0; that must not count as a pass.
    assert [it["pass"] for it in items] == [True, False]
    assert [it["outcome"] for it in items] == ["correct_abstain", "wrong_answer"]


@pytest.mark.parametrize("mode, expected", [
    ("retrieved", "retrieved ctx"), ("no_ctx", ""), ("oracle", "the gold passage"),
])
def test_context_modes(mode, expected):
    quiz = [{"user": "Q?", "assistant": "A", "keywords": ["a"], "gold_context": "the gold passage"}]
    engine = _fake_engine({"Q?": "a"}, contexts={"Q?": "retrieved ctx"})
    runs = bl.run_suite(engine, quiz, QUERIES, GEN, seeds=[0], context_mode=mode)
    assert runs["quiz_greedy"]["items"][0]["context"] == expected
    assert runs["quiz_sampled"]["items"][0]["context"] == expected


def test_unknown_context_mode_is_refused():
    with pytest.raises(ValueError, match="context_mode"):
        bl.run_suite(_fake_engine({}), QUIZ, QUERIES, GEN, seeds=[0], context_mode="gold")


def test_agent_without_corpus_has_no_retrieval_run():
    engine = _fake_engine({QUIZ[0]["user"]: "speed becomes 0"})
    engine.corpus = None
    runs = bl.run_suite(engine, QUIZ, QUERIES, GEN, seeds=[0])
    assert runs["retrieval"] is None
    assert runs["quiz_greedy"]["items"][0]["pass"]


def test_build_baseline_records_provenance(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "a.txt").write_text("alpha", encoding="utf-8")
    (corpus / "b.txt").write_text("beta", encoding="utf-8")
    ckpt = tmp_path / "ckpt" / "step_0000010.pt"
    ckpt.parent.mkdir()
    torch.save({"step": 10, "config": {"d_model": 8}, "model": {}}, ckpt)
    quiz = tmp_path / "quiz.jsonl"
    quiz.write_text("\n".join(json.dumps(q) for q in QUIZ), encoding="utf-8")
    reg_path = tmp_path / "agents.json"
    reg_path.write_text(json.dumps({"saga": {
        "display_name": "Saga", "checkpoint": "ckpt/step_0000010.pt", "vocab": "bpe.json",
        "corpus_dirs": ["corpus/"], "gen_config": GEN, "crag": True,
    }}), encoding="utf-8")

    from grimoire_ai.agents.registry import AgentRegistry
    registry = AgentRegistry(reg_path)
    runs = bl.run_suite(_fake_engine({}), QUIZ, QUERIES, GEN, seeds=[0])
    doc = bl.build_baseline(
        name="cand", runs=runs, registry=registry, agent_key="saga", checkpoint_path=ckpt,
        quiz_path=quiz, queries=QUERIES, seeds=[0], repo_root=tmp_path, device="cpu",
        created="2026-12-19",
    )
    assert doc["schema_version"] == bl.SCHEMA_VERSION and doc["suite"]["version"] == bl.SUITE_VERSION
    assert doc["suite"]["context_mode"] == "retrieved"
    assert doc["checkpoint"]["path"] == "ckpt/step_0000010.pt"
    assert doc["checkpoint"]["sha256"] == bl.sha256_file(ckpt)
    assert doc["checkpoint"]["step"] == 10 and doc["checkpoint"]["provenance"] is None
    assert doc["suite"]["quiz"] == {"path": "quiz.jsonl", "sha256": bl.sha256_file(quiz), "items": 3}
    assert doc["corpus"]["files"] == 2 and len(doc["corpus"]["manifest_sha256"]) == 64
    assert doc["agent"]["crag"] is True and doc["agent"]["gen_config"] == GEN
    assert "checkpoint" not in doc["agent"]

    out = tmp_path / "evals" / "cand.json"
    bl.write_baseline(out, doc)
    assert bl.load_baseline(out) == doc
    sha = doc["checkpoint"]["sha256"]
    assert bl.find_baselines_for_checkpoint(out.parent, sha) == [out]
    assert bl.find_baselines_for_checkpoint(out.parent, "0" * 64) == []
    aa = out.parent / "cand-aa.json"
    bl.write_baseline(aa, doc)
    assert bl.find_baselines_for_checkpoint(out.parent, sha, exclude=[aa]) == [out]
    assert len(bl.find_baselines_for_checkpoint(out.parent, sha)) == 2


def _ref_doc(quiz="quiz", mode=None, **agent) -> dict:
    doc = _baseline("r", [True], [[True]], [True])
    doc["suite"]["quiz"]["sha256"] = quiz
    if mode:
        doc["suite"]["context_mode"] = mode
    doc["agent"] = {"key": "saga", "agents_json_sha256": "x", "corpus_dirs": [], "crag": True, **agent}
    return doc


def test_default_reference_keeps_production_as_configured(tmp_path):
    current = {"key": "saga", "corpus_dirs": [], "crag": True, "retrieval_backend": "lexical"}
    docs = {
        "prod.json": _ref_doc(),
        "old-retrieval.json": _ref_doc(corpus_dirs=["c/"]),
        "no-ctx.json": _ref_doc(mode="no_ctx"),
        "dev.json": _ref_doc(quiz="dev"),
    }
    for name, doc in docs.items():
        bl.write_baseline(tmp_path / name, doc)
    paths = [tmp_path / n for n in docs]
    candidate = _ref_doc(quiz="quiz")
    # retrieval_backend is missing from the files: a setting added later had its default.
    assert bl.default_reference(paths, candidate, current) == [tmp_path / "prod.json"]
    assert bl.default_reference(paths, _ref_doc(mode="no_ctx"), current) == [tmp_path / "no-ctx.json"]
    fts = {**current, "retrieval_backend": "fts5"}
    assert bl.default_reference(paths, candidate, fts) == []


def test_agent_fields_skip_checkpoint_and_labels():
    from grimoire_ai.agents.registry import AgentConfig

    fields = bl.agent_fields(AgentConfig(key="saga", display_name="Saga", description="d",
                                         checkpoint="c.pt", vocab="v.json"))
    assert "checkpoint" not in fields and "display_name" not in fields
    assert fields["retrieval_backend"] == "lexical"
    assert fields["retrieval_tiers"] == []


def test_agent_fields_record_tiers_as_json(tmp_path):
    from grimoire_ai.agents.registry import AgentConfig, RetrievalTier

    cfg = AgentConfig(key="saga", display_name="Saga", description="d", checkpoint="c.pt", vocab="v.json",
                      retrieval_backend="fts5",
                      retrieval_tiers=[RetrievalTier("rules", ("srd_*.txt",)),
                                       RetrievalTier("forum", ("rpg_se_*.txt",), 8.0)])
    fields = bl.agent_fields(cfg)
    assert fields["retrieval_tiers"] == [
        {"name": "rules", "include": ["srd_*.txt"], "fallback_below": None},
        {"name": "forum", "include": ["rpg_se_*.txt"], "fallback_below": 8.0},
    ]
    # Written and read back, it is the same agent (what default_reference compares).
    doc = _ref_doc(**fields)
    bl.write_baseline(tmp_path / "t.json", doc)
    assert bl.load_baseline(tmp_path / "t.json")["agent"]["retrieval_tiers"] == fields["retrieval_tiers"]
    assert bl.default_reference([tmp_path / "t.json"], _ref_doc(quiz="quiz"), {"key": "saga", **fields}) == [
        tmp_path / "t.json"]


def test_corpus_manifest_changes_with_content(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("one", encoding="utf-8")
    before = bl.corpus_manifest([f], tmp_path)
    f.write_text("two", encoding="utf-8")
    assert bl.corpus_manifest([f], tmp_path)["manifest_sha256"] != before["manifest_sha256"]


# ---------------------------------------------------------------------------
# Registry hooks used by the suite
# ---------------------------------------------------------------------------

def test_build_engine_checkpoint_override(tmp_path):
    from grimoire_ai.agents.registry import AgentRegistry

    (tmp_path / "prod.pt").write_text("x")
    (tmp_path / "cand.pt").write_text("x")
    reg_path = tmp_path / "agents.json"
    reg_path.write_text(json.dumps({"saga": {
        "display_name": "Saga", "checkpoint": "prod.pt", "vocab": "bpe.json",
    }}), encoding="utf-8")
    reg = AgentRegistry(reg_path)
    with patch("grimoire_ai.llm.inference.engine.InferenceEngine") as engine_cls:
        reg.build_engine("saga", checkpoint=tmp_path / "cand.pt")
        assert Path(engine_cls.call_args.kwargs["checkpoint_path"]).name == "cand.pt"
        reg.build_engine("saga")
        assert Path(engine_cls.call_args.kwargs["checkpoint_path"]).name == "prod.pt"


def test_corpus_files_lists_agent_corpus(tmp_path):
    from grimoire_ai.agents.registry import AgentRegistry

    (tmp_path / "c").mkdir()
    for n in ("b.txt", "a.txt", "skip.md"):
        (tmp_path / "c" / n).write_text("x", encoding="utf-8")
    reg_path = tmp_path / "agents.json"
    reg_path.write_text(json.dumps({"saga": {
        "display_name": "Saga", "checkpoint": "p.pt", "vocab": "v.json", "corpus_dirs": ["c/", "c/"],
    }}), encoding="utf-8")
    assert [p.name for p in AgentRegistry(reg_path).corpus_files("saga")] == ["a.txt", "b.txt"]


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def test_mcnemar_exact_known_values():
    assert bl.mcnemar_exact(0, 0) == 1.0
    assert bl.mcnemar_exact(10, 0) == pytest.approx(2 / 1024)
    assert bl.mcnemar_exact(5, 5) == 1.0
    # 2 * P(X <= 1), X ~ Binomial(8, 1/2) = 2 * 9/256
    assert bl.mcnemar_exact(1, 7) == pytest.approx(18 / 256)


def test_holm_step_down():
    assert bl.holm([0.01, 0.04, 0.03]) == [True, False, False]
    assert bl.holm([0.01, 0.02, 0.03]) == [True, True, True]
    assert bl.holm([0.2, 0.01]) == [False, True]


def test_paired_bootstrap_edge_cases():
    assert bl.paired_bootstrap([0.0] * 20, resamples=500) == (0.0, 0.0, 0.0, 1.0)
    mean, low, high, p = bl.paired_bootstrap([0.1] * 20, resamples=500)
    assert mean == pytest.approx(0.1) and low > 0 and p == 0.0
    mean, *_ = bl.paired_bootstrap([1.0, 0.0], weights=[3, 1], resamples=10)
    assert mean == pytest.approx(0.75)


def test_procedure_check_null_coverage_and_mcnemar_level():
    """A2 (synthetic): no true difference between two checkpoints.

    Each item has its own difficulty; both checkpoints pass it independently
    with the same probability. Over 400 simulated comparisons of 49 items,
    the 95% interval should cover 0 about 95% of the time and the exact
    McNemar test should reject at most about 5% of the time.
    """
    rng = np.random.default_rng(12345)
    sims, n = 400, 49
    covered = rejected = 0
    for k in range(sims):
        p_item = rng.beta(1.0, 3.0, size=n)
        cand = rng.random(n) < p_item
        ref = rng.random(n) < p_item
        diffs = cand.astype(float) - ref.astype(float)
        _, low, high, _ = bl.paired_bootstrap(diffs, resamples=2000, seed=k)
        covered += low <= 0 <= high
        b, c = int(np.sum(cand & ~ref)), int(np.sum(~cand & ref))
        rejected += bl.mcnemar_exact(b, c) <= 0.05
    assert 0.92 <= covered / sims <= 0.985
    assert rejected / sims <= 0.07


def test_procedure_check_detects_a_large_difference():
    rng = np.random.default_rng(7)
    sims, n, detected = 200, 49, 0
    for k in range(sims):
        p_item = rng.beta(1.0, 3.0, size=n)
        ref = rng.random(n) < p_item
        cand = rng.random(n) < np.minimum(p_item + 0.35, 1.0)
        _, low, _, _ = bl.paired_bootstrap(cand.astype(float) - ref.astype(float), resamples=1000, seed=k)
        detected += low > 0
    assert detected / sims >= 0.8


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------

def test_compare_identical_baselines_is_no_difference_and_no_ship():
    ref = _baseline("prod", [True, False] * 10, [[True, False, True]] * 20, [True, False])
    result = bl.compare(ref, ref, resamples=500)
    assert all(m.verdict == "no difference" for m in result.metrics)
    assert not result.win and not result.regression and not result.ship
    retrieval = next(m for m in result.metrics if m.metric == "retrieval.hit_rate")
    assert "unchanged by construction" in retrieval.note


def test_compare_clear_win_ships():
    n = 40
    ref = _baseline("prod", [False] * n, [[False] * 5] * n, [True, False])
    cand = _baseline("cand", [True] * 30 + [False] * 10, [[True] * 5] * 30 + [[False] * 5] * 10,
                     [True, False])
    result = bl.compare(cand, ref, resamples=1000)
    by = {m.metric: m for m in result.metrics}
    assert by["quiz_greedy.pass_rate"].extra == {"candidate_only": 30, "reference_only": 0}
    assert by["quiz_sampled.pass_rate"].verdict == "better" and by["quiz_sampled.pass_rate"].holm_rejected
    assert result.win and not result.regression and result.ship
    md = result.to_markdown()
    assert "| **quiz_sampled.pass_rate** |" in md and "**Ship.**" in md


def test_compare_regression_blocks_ship():
    n = 40
    ref = _baseline("prod", [True] * n, [[True] * 5] * n, [True, False], f1=[0.2] * n)
    cand = _baseline("cand", [True] * n, [[True] * 5] * n, [True, False], f1=[0.05] * n)
    result = bl.compare(cand, ref, resamples=1000)
    by = {m.metric: m for m in result.metrics}
    assert by["quiz_sampled.token_f1"].verdict == "worse"
    assert result.regression and not result.ship


def test_compare_reports_grounding_rows_without_gating_on_them():
    n = 40
    ref = _with_grounding(_baseline("prod", [True] * n, [[True] * 5] * n, [True, False]),
                          wrong=[True] * n, supported=[0.2] * n)
    cand = _with_grounding(_baseline("cand", [True] * n, [[True] * 5] * n, [True, False]),
                           wrong=[False] * n, supported=[0.9] * n)
    result = bl.compare(cand, ref, resamples=1000)
    by = {m.metric: m for m in result.metrics}
    wrong = by["quiz_sampled.wrong_answer_rate"]
    assert wrong.diff == -1.0 and wrong.verdict == "better" and not wrong.higher_is_better
    assert by["quiz_greedy.supported_token_rate"].verdict == "better"
    # Undefined everywhere: reported, never a verdict.
    assert by["quiz_greedy.number_precision"].n_items == 0
    assert by["quiz_greedy.number_precision"].verdict == "no difference"
    assert not any(m.primary for m in result.metrics if "rate" in m.metric and "pass" not in m.metric
                   and "hit" not in m.metric)
    assert not result.win      # grounding rows never make a win on their own


def test_compare_skips_grounding_rows_for_old_baselines():
    ref = _baseline("prod", [True, False] * 10, [[True, False, True]] * 20, [True, False])
    names = [m.metric for m in bl.compare(ref, ref, resamples=200).metrics]
    assert not any("wrong_answer" in n for n in names)


def test_compare_across_context_modes_is_a_diagnostic_not_a_ship():
    n = 40
    ref = _baseline("prod-no_ctx", [False] * n, [[False] * 5] * n, [True, False])
    cand = _baseline("prod-oracle", [True] * n, [[True] * 5] * n, [True, False])
    cand["suite"]["context_mode"] = "oracle"
    ref["suite"]["context_mode"] = "no_ctx"
    result = bl.compare(cand, ref, resamples=500)
    assert result.win and not result.ship
    assert result.context_modes == ("oracle", "no_ctx")
    assert "Context modes differ" in result.to_markdown()
    # Files written before A8b have no mode recorded: they were retrieved.
    del cand["suite"]["context_mode"], ref["suite"]["context_mode"]
    assert bl.compare(cand, ref, resamples=500).ship


def test_compare_without_retrieval_on_one_side_skips_the_hit_rate():
    n = 40
    ref = _baseline("prod", [False] * n, [[False] * 5] * n, [True, False])
    cand = _baseline("no-corpus", [True] * 30 + [False] * 10,
                     [[True] * 5] * 30 + [[False] * 5] * 10, [True, False])
    cand["runs"]["retrieval"] = None
    result = bl.compare(cand, ref, resamples=1000)
    assert "retrieval.hit_rate" not in [m.metric for m in result.metrics]
    assert result.notes and "candidate agent has no corpus" in result.notes[0]
    assert result.win and result.ship      # decided by the quiz metrics
    assert "Note: retrieval.hit_rate not compared" in result.to_markdown()


def test_compare_refuses_different_suites_and_items():
    a = _baseline("a", [True, False], [[True, True]] * 2, [True])
    with pytest.raises(ValueError, match="suite.version"):
        bl.compare(a, _baseline("b", [True, False], [[True, True]] * 2, [True], version=2))
    c = _baseline("c", [True, False, True], [[True, True]] * 3, [True])
    with pytest.raises(ValueError, match="items of 'quiz_greedy' differ"):
        bl.compare(a, c)


def test_compare_allows_different_seed_lists():
    a = _baseline("a", [True, False], [[True, True, False]] * 2, [True])
    b = _baseline("b", [True, False], [[False, True]] * 2, [True])
    assert bl.compare(a, b, resamples=200).metrics


def test_heldout_loss_is_a_gate_only_when_both_are_held_out():
    ref = _baseline("prod", [True] * 4, [[True]] * 4, [True])
    cand = _baseline("cand", [True] * 4, [[True]] * 4, [True])
    docs = lambda loss: [{"id": f"d{i}", "loss": loss, "tokens": 100} for i in range(5)]
    ref["runs"]["heldout_loss"] = {"loss": 3.0, "documents": docs(3.0), "contamination": "unknown"}
    cand["runs"]["heldout_loss"] = {"loss": 2.5, "documents": docs(2.5), "contamination": "held_out"}
    m = next(m for m in bl.compare(cand, ref, resamples=200).metrics if m.metric == "heldout_loss")
    assert not m.primary and "not a gate" in m.note and m.verdict == "better"
    ref["runs"]["heldout_loss"]["contamination"] = "held_out"
    m = next(m for m in bl.compare(cand, ref, resamples=200).metrics if m.metric == "heldout_loss")
    assert m.primary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _load_cli():
    spec = importlib.util.spec_from_file_location("baseline_cli", ROOT / "scripts" / "eval" / "baseline.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_cli_parse_seeds():
    cli = _load_cli()
    assert cli.parse_seeds("0-9") == list(range(10))
    assert cli.parse_seeds("10-12,20") == [10, 11, 12, 20]
    with pytest.raises(Exception):
        cli.parse_seeds("3,3")


def test_cli_compare_prints_markdown(tmp_path, capsys):
    cli = _load_cli()
    ref = _baseline("prod", [True, False] * 5, [[True, False]] * 10, [True])
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text(json.dumps(ref), encoding="utf-8")
    b.write_text(json.dumps(ref), encoding="utf-8")
    assert cli.main(["compare", str(a), str(b), "--markdown", "--resamples", "200"]) == 0
    assert "Do not ship" in capsys.readouterr().out


def test_cli_compare_refuses_an_ambiguous_default_reference(tmp_path, capsys):
    cli = _load_cli()
    ckpt = tmp_path / "prod.pt"
    ckpt.write_bytes(b"weights")
    reg = tmp_path / "agents.json"
    reg.write_text(json.dumps({"saga": {"display_name": "Saga", "checkpoint": "prod.pt",
                                         "vocab": "v.json"}}), encoding="utf-8")
    from grimoire_ai.agents.registry import AgentRegistry

    doc = _baseline("prod", [True, False], [[True, False]] * 2, [True])
    doc["checkpoint"] = {"sha256": bl.sha256_file(ckpt)}
    doc["agent"] = bl.agent_fields(AgentRegistry(reg).get("saga"))
    d = tmp_path / "baselines"
    for name in ("prod", "prod-aa", "other-aa"):
        bl.write_baseline(d / f"{name}.json", {**doc, "name": name})
    # Same checkpoint, settings production no longer has: never the default reference.
    bl.write_baseline(d / "old-settings.json", {**doc, "name": "old", "agent": {**doc["agent"], "crag": True}})
    args = ["--registry", str(reg), "compare", "--baselines-dir", str(d), "--resamples", "100"]
    assert cli.main(args[:3] + [str(d / "prod-aa.json")] + args[3:]) == 1
    out = capsys.readouterr().out
    assert "name the reference" in out and "old-settings" not in out
    (d / "other-aa.json").unlink()
    assert cli.main(args[:3] + [str(d / "prod-aa.json")] + args[3:]) == 0
    assert "ship: False" in capsys.readouterr().out
    (d / "prod.json").unlink()
    assert cli.main(args[:3] + [str(d / "prod-aa.json")] + args[3:]) == 1
    assert "other settings" in capsys.readouterr().out
