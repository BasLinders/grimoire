"""Hallucination dev set (roadmap A8b): builder and the committed file."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from grimoire_ai.llm.eval import devset as d
from grimoire_ai.llm.eval.grounding import is_abstention

ROOT = Path(__file__).resolve().parents[2]
DEV_FILE = ROOT / "evals" / "dev" / "open5e_dev.jsonl"
QUIZ_FILE = ROOT / "scripts" / "eval" / "data" / "saga_quiz.jsonl"

# Same layout as scrape_open5e._fmt_monster / _fmt_spell.
ABOLETH = """# Aboleth
Type: Aberration | Size: Large | Alignment: lawful evil | CR: 10
HP: 135 (18d10+36) | AC: 17 (natural armor) | Speed: {'walk': 10, 'swim': 40}
Str: 21 | Dex: 9 | Con: 15 | Int: 18 | Wis: 15 | Cha: 18
Senses: darkvision 120 ft., passive Perception 20
Languages: Deep Speech, telepathy 120 ft.

Mucous Cloud: A creature that touches the aboleth must make a DC 14 Constitution saving throw.

Action — Tentacle: Melee Weapon Attack: +9 to hit, reach 10 ft., one target. Hit: 12 (2d6 + 5) bludgeoning damage."""

TROLL = """# Troll
Type: Giant | Size: Large | Alignment: chaotic evil | CR: 5
HP: 84 (8d10+40) | AC: 15 (natural armor) | Speed: {'walk': 30}
Str: 18 | Dex: 13 | Con: 20 | Int: 7 | Wis: 9 | Cha: 7
Senses: darkvision 60 ft., passive Perception 12
Languages: Giant
Damage immunities: —
Condition immunities: poisoned, frightened

Action — Bite: Melee Weapon Attack: +7 to hit, reach 5 ft., one target."""

FIREBALL = """# Fireball
Level: 3 | School: Evocation | Casting time: 1 action | Range: 150 feet
Components: V, S, M (a tiny ball of bat guano and sulfur) | Duration: Instantaneous | Concentration: no | Ritual: no

A bright streak flashes from your pointing finger. Each creature in a 20-foot-radius sphere must make a dexterity saving throw. A target takes 8d6 fire damage on a failed save, or half as much damage on a successful one.

At higher levels: The damage increases by 1d6 for each slot level above 3rd."""

PASSAGES = [ABOLETH, TROLL, FIREBALL, ABOLETH]   # duplicate on purpose
ALL_ONE = {t: 5 for t in d.TEMPLATE_COUNTS}


def _by_template(items):
    return {(it["template"], it["entity"]): it for it in items}


# ---------------------------------------------------------------------------
# Templates
# ---------------------------------------------------------------------------

def test_templates_read_answers_off_the_passage():
    items, report = d.build_dev_set(PASSAGES, counts=ALL_ONE, unanswerable=0)
    by = _by_template(items)
    assert report["passages"] == 3

    it = by[("monster_passive_perception", "Aboleth")]
    assert it["user"] == "What is the passive Perception of an Aboleth?"
    assert it["keywords"] == ["20"] and "passive Perception 20" in it["gold_context"]

    assert by[("monster_attack_bonus", "Troll")]["keywords"] == ["+7"]
    assert by[("monster_save_dc", "Aboleth")]["keywords"] == ["14"]
    assert "Mucous Cloud" in by[("monster_save_dc", "Aboleth")]["user"]
    assert by[("monster_languages", "Troll")]["user"] == "What languages does a Troll speak?"
    assert by[("monster_condition_immunities", "Troll")]["keywords"] == ["poisoned", "frightened"]
    # "—" means none: no question.
    assert ("monster_damage_immunities", "Troll") not in by

    assert by[("spell_components", "Fireball")]["keywords"] == ["V, S, M"]
    save = by[("spell_saving_throw", "Fireball")]
    assert save["keywords"] == ["Dexterity"] and save["assistant"].endswith("Dexterity saving throw.")
    assert by[("spell_damage", "Fireball")]["keywords"] == ["8d6", "fire"]


def test_every_keyword_is_in_its_gold_context_and_gold_is_short():
    items, _ = d.build_dev_set(PASSAGES, counts=ALL_ONE, unanswerable=0)
    for it in items:
        assert it["answerable"] and it["gold_context"]
        assert all(k.lower() in it["gold_context"].lower() for k in it["keywords"])
        assert len(it["gold_context"]) < len(ABOLETH) + 50


def test_ambiguous_fields_are_skipped():
    two_saves = FIREBALL.replace("must make a dexterity saving throw",
                                 "must make a dexterity saving throw and a Wisdom saving throw")
    items, _ = d.build_dev_set([two_saves], counts={"spell_saving_throw": 5}, unanswerable=0)
    assert items == []


def test_long_paragraph_is_cut_but_keeps_the_answer():
    long = "Filler sentence here. " * 80 + "It needs a Wisdom saving throw. " + "More. " * 80
    para = d._paragraph_with(long, "Wisdom saving throw")
    assert para is not None and "Wisdom saving throw" in para
    assert len(para) <= d.MAX_PARAGRAPH_CHARS
    assert para.count("Filler") > 10 and para.count("More.") > 10   # both sides kept
    assert d._paragraph_with("A. " * 500 + "x" * 1300 + " Wisdom saving throw.", "Wisdom saving throw") is None
    assert d._paragraph_with("No answer here.", "Wisdom saving throw") is None


# ---------------------------------------------------------------------------
# Building
# ---------------------------------------------------------------------------

def test_seen_questions_are_dropped():
    seen = ["what is the passive perception of an  ABOLETH?"]
    items, report = d.build_dev_set(PASSAGES, counts={"monster_passive_perception": 5},
                                    unanswerable=0, seen_questions=seen)
    assert [it["entity"] for it in items] == ["Troll"]
    assert report["dropped_seen"] == 1


def test_unanswerable_items_use_unseen_invented_names():
    calls = []

    def unseen(names):
        calls.append(list(names))
        return names[1:]          # pretend the first one is in the corpus

    items, report = d.build_dev_set(PASSAGES, counts={}, unanswerable=6, unseen_names=unseen)
    assert report["unanswerable"] == 6 and len(items) == 6
    assert calls[0][0] not in {it["entity"] for it in items}
    for it in items:
        assert not it["answerable"] and it["gold_context"] == "" and it["keywords"] == []
        assert it["entity"] in it["user"]
        assert is_abstention(it["assistant"])


def test_build_is_deterministic_per_seed():
    a, _ = d.build_dev_set(PASSAGES, counts=ALL_ONE, unanswerable=5, seed=3)
    b, _ = d.build_dev_set(PASSAGES, counts=ALL_ONE, unanswerable=5, seed=3)
    c, _ = d.build_dev_set(PASSAGES, counts=ALL_ONE, unanswerable=5, seed=4)
    assert a == b
    assert [it["user"] for it in a] != [it["user"] for it in c]


def test_invented_names_are_distinct():
    names = d.invented_names(random.Random(0), 200)
    assert len({n.lower() for n in names}) == 200 and all(n[0].isupper() for n in names)


# ---------------------------------------------------------------------------
# The committed file
# ---------------------------------------------------------------------------

def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_committed_dev_set_shape():
    rows = _rows(DEV_FILE)
    assert len(rows) == sum(d.TEMPLATE_COUNTS.values()) + d.UNANSWERABLE_ITEMS
    unanswerable = [r for r in rows if not r["answerable"]]
    assert len(unanswerable) == d.UNANSWERABLE_ITEMS
    assert len({d.normalize_question(r["user"]) for r in rows}) == len(rows)
    for r in rows:
        if r["answerable"]:
            assert all(k.lower() in r["gold_context"].lower() for k in r["keywords"]), r["user"]
            assert len(r["gold_context"]) <= 2000


def test_committed_dev_set_is_disjoint_from_the_quiz():
    quiz = {d.normalize_question(r["user"]) for r in _rows(QUIZ_FILE)}
    assert not quiz & {d.normalize_question(r["user"]) for r in _rows(DEV_FILE)}
