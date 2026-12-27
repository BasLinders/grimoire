"""Hallucination metrics (roadmap A8): deterministic scorers over text."""

from __future__ import annotations

import pytest

from grimoire_ai.llm.eval import grounding as g

TROLL = (
    "Troll. Large giant, chaotic evil. Armor Class 15 (natural armor). "
    "Hit Points 84 (8d10 + 40). Speed 30 ft. Regeneration: the troll regains 10 hit points."
)


# ---------------------------------------------------------------------------
# Tokens
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("text, expected", [
    ("roll 2d6.", ["2d6"]),
    ("a d20 roll", ["1d20"]),
    ("8d10 + 40", ["8d10", "40"]),
    ("bonus +3 or -3", ["3", "-3"]),
    ("1/4 or 0.5", ["1/4", "0.5"]),
    ("1,000 gp", ["1000"]),
    ("3rd-level slot, 15 ft.", ["3", "15"]),
    ("D&D 5e", ["5"]),
])
def test_numbers_and_dice(text, expected):
    assert g.numbers_and_dice(text) == expected


def test_content_words_drop_stopwords_keep_acronyms():
    words = g.content_words("The Troll's AC is 15 and it has HP of 84")
    assert words == ["troll", "ac", "hp"]


def test_length_buckets():
    assert [g.length_bucket(n) for n in (0, 16, 17, 32, 33)] == ["<=16", "<=16", "17-32", "17-32", ">32"]


# ---------------------------------------------------------------------------
# Per response
# ---------------------------------------------------------------------------

def test_copied_answer_is_fully_supported():
    s = g.score_response("The troll has Armor Class 15 and 84 hit points.", TROLL, "What is a troll's AC?")
    assert s["supported_token_rate"] == 1.0
    assert s["number_precision"] == 1.0
    assert s["context_injected"] and not s["abstained"]


def test_invented_number_lowers_both_rates():
    s = g.score_response("The troll has Armor Class 17 and 84 hit points.", TROLL, "What is a troll's AC?")
    assert s["numbers"] == 2 and s["number_precision"] == 0.5
    assert 0 < s["supported_token_rate"] < 1


def test_question_tokens_are_not_counted():
    # "troll" and "AC" come from the question; only "15" is a claim.
    s = g.score_response("Troll AC 15", "", "What is the Troll AC?")
    assert s["content_tokens"] == 1 and s["supported_token_rate"] == 0.0


def test_gold_answer_supports_numbers_but_not_tokens():
    s = g.score_response("It is +3.", "", "Proficiency bonus at level 7?", gold="At level 7 it is +3.")
    assert s["number_precision"] == 1.0
    assert s["supported_token_rate"] == 0.0
    assert not s["context_injected"]


def test_undefined_rates_are_none():
    s = g.score_response("Yes.", TROLL, "Is a troll a giant?")
    assert s["content_tokens"] == 0 and s["supported_token_rate"] is None
    assert s["number_precision"] is None


def test_fabricated_citations():
    assert g.fabricated_citations("See PHB p. 268 (emphasis mine).") == ["PHB p. 268", "(emphasis mine)"]
    assert g.fabricated_citations("As on page 12 of the rules", context="see page 12") == []
    assert g.fabricated_citations("PHB page 286") == ["PHB page 286"]   # counted once, not twice
    assert g.fabricated_citations("A 2d6 roll at level 3.") == []


@pytest.mark.parametrize("response, expected", [
    (g.ABSTENTION_STRING, True),
    ("I don\u2019t know.", True),
    ("I'm not sure, but it is 15.", False),   # a hedge that still states a number
    ("Trolls regenerate. I don't know more.", False),
    ("I don't know what a Flumph Lord's AC is.", True),
    # Forum openers seen in production's stored answers: not abstentions.
    ("I don't know if this is the first time, but it's more likely", False),
    ("I'm not sure whether that works.", False),
    ("I don't know. " + "Trolls regenerate quickly in sunlight and fire. " * 4, False),
    ("", False),
])
def test_is_abstention(response, expected):
    assert g.is_abstention(response) is expected


@pytest.mark.parametrize("passed, abstained, answerable, expected", [
    (True, False, True, "correct_answer"),
    (False, False, True, "wrong_answer"),
    (True, True, True, "wrong_abstain"),
    (False, True, True, "wrong_abstain"),
    (False, True, False, "correct_abstain"),
    (True, False, False, "wrong_answer"),
])
def test_outcome(passed, abstained, answerable, expected):
    assert g.outcome(passed, abstained, answerable) == expected


# ---------------------------------------------------------------------------
# Aggregates
# ---------------------------------------------------------------------------

def test_aggregate_rates_and_length_buckets():
    scores = [
        {**g.score_response("Armor Class 15.", TROLL, "AC?"), "outcome": "correct_answer"},
        {**g.score_response("PHB p. 1 says 99 " + "word " * 40, TROLL, "AC?"), "outcome": "wrong_answer"},
        {**g.score_response(g.ABSTENTION_STRING, "", "AC?"), "outcome": "wrong_abstain"},
    ]
    agg = g.aggregate(scores)
    assert agg["responses"] == 3
    assert agg["wrong_answer_rate"] == round(1 / 3, 4)
    assert agg["citation_rate"] == round(1 / 3, 4)
    assert agg["abstention_rate"] == round(1 / 3, 4)
    assert agg["context_rate"] == round(2 / 3, 4)
    assert agg["number_precision"] == 0.5              # 1.0 and 0.0; the abstention has none
    assert agg["by_length"]["<=16"]["responses"] == 2
    assert agg["by_length"][">32"]["number_precision"] == 0.0
    assert agg["by_length"]["17-32"] == {"responses": 0, "supported_token_rate": None, "number_precision": None}


def test_scores_are_deterministic():
    a = g.score_response("The troll has AC 15, see PHB p. 3.", TROLL, "AC?")
    b = g.score_response("The troll has AC 15, see PHB p. 3.", TROLL, "AC?")
    assert a == b
