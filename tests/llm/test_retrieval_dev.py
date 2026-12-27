"""Unit tests for the offline dev-set retrieval eval (grimoire_ai/llm/eval/retrieval_dev.py)."""

from __future__ import annotations

from grimoire_ai.corpus.corpus import QueryResult
from grimoire_ai.llm.eval.retrieval_dev import evaluate, passage_hit

ITEMS = [
    {"user": "AC of a Goblin?", "entity": "Goblin", "keywords": ["15"], "template": "ac", "answerable": True},
    {"user": "AC of an Orc?", "entity": "Orc", "keywords": ["13"], "template": "ac", "answerable": True},
    {"user": "AC of a Zorbler?", "entity": "Zorbler", "keywords": [], "template": "none", "answerable": False},
]

PASSAGES = {
    "goblin": [("# Goblin\nAC: 15", 20.0), ("# Orc\nAC: 13", 5.0)],
    "orc": [("# Goblin\nAC: 15", 9.0), ("# Orc\nAC: 13", 8.0)],
    "zorbler": [("# Orc\nAC: 13", 2.0)],
}


def _retrieve(question: str, k: int) -> list[QueryResult]:
    key = next(name for name in PASSAGES if name in question.lower())
    return [QueryResult((), None, score, "src", text) for text, score in PASSAGES[key][:k]]


def test_passage_hit_needs_entity_and_every_keyword():
    item = ITEMS[0]
    assert passage_hit(["# goblin", "ac: 15"], item)
    assert not passage_hit(["# Goblin\nAC: 13"], item)
    assert not passage_hit(["AC: 15"], item)


def test_evaluate_hit_at_k_and_score_groups():
    res = evaluate(_retrieve, ITEMS, ks=(1, 3))
    assert res["answerable"] == 2 and res["items"] == 3
    assert res["hit_at"] == {"1": 0.5, "3": 1.0}
    assert res["by_template"]["ac"] == {"n": 2, "hit@1": 0.5, "hit@3": 1.0}
    assert res["top1_scores"]["hit"]["n"] == 1 and res["top1_scores"]["hit"]["p50"] == 20.0
    assert res["top1_scores"]["miss"]["p50"] == 9.0
    assert res["top1_scores"]["unanswerable"]["p50"] == 2.0
    assert "hits" not in res["records"][2]


def test_evaluate_counts_empty_results():
    res = evaluate(lambda q, k: [], ITEMS, ks=(1,))
    assert res["no_result"] == 3 and res["hit_at"] == {"1": 0.0}
    assert res["top1_scores"]["hit"] == {"n": 0}
