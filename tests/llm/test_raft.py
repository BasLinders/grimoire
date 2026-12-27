"""Unit tests for D8's retrieval-shaped fine-tune data (grimoire_ai/llm/data/raft.py)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from grimoire_ai.corpus.fts import FtsCorpus
from grimoire_ai.llm.data import raft
from grimoire_ai.llm.eval.devset import TEMPLATE_COUNTS, Passage
from grimoire_ai.llm.eval.grounding import ABSTENTION_STRING

ABOLETH = """# Aboleth
Type: Aberration | Size: Large | Alignment: lawful evil | CR: 10
HP: 135 (18d10+36) | AC: 17 (natural armor) | Speed: {'walk': 10, 'swim': 40}
Str: 21 | Dex: 9 | Con: 15 | Int: 18 | Wis: 15 | Cha: 18
Senses: darkvision 120 ft., passive Perception 20
Languages: Deep Speech, telepathy 120 ft.
Skills: {'history': 12, 'perception': 10}
Damage resistances: cold

Amphibious: The aboleth can breathe air and water.

Mucous Cloud: A creature that touches the aboleth must make a DC 14 Constitution saving throw.

Action — Multiattack: The aboleth makes three tentacle attacks.

Action — Tentacle: Melee Weapon Attack: +9 to hit, reach 10 ft., one target."""

GOBLIN = """# Goblin
Type: Humanoid | Size: Small | Alignment: neutral evil | CR: 1/4
HP: 7 (2d6) | AC: 15 (leather armor, shield) | Speed: {'walk': 30}
Str: 8 | Dex: 14 | Con: 10 | Int: 10 | Wis: 8 | Cha: 8
Senses: darkvision 60 ft., passive Perception 9

Nimble Escape: The goblin can take the Disengage or Hide action as a bonus action."""

SHIELD = """# Shield
Level: 1 | School: Abjuration | Casting time: 1 reaction | Range: Self
Components: V, S | Duration: 1 round | Concentration: no | Ritual: no

An invisible barrier of magical force appears and protects you."""

#: Distractor files: other creatures with the same kinds of fields.
OTHERS = """# Kraken
Type: Monstrosity | Size: Gargantuan | Alignment: chaotic evil | CR: 23
Senses: truesight 120 ft. The kraken can breathe air and water and swims fast.

# Merfolk
Type: Humanoid | Size: Medium | Alignment: neutral | CR: 1/8
Amphibious: The merfolk can breathe air and water. Its swim speed is 40 ft.

# Sahuagin
Type: Humanoid | Size: Medium | Alignment: lawful evil | CR: 1/2
Limited Amphibiousness: The sahuagin can breathe air and water, but it needs to be submerged."""


def encode(text: str) -> list[str]:
    """One token per word: enough to test budgets."""
    return text.split()


@pytest.fixture
def corpus(tmp_path):
    files = {"open5e_monsters.txt": ABOLETH + "\n\n" + GOBLIN, "open5e_spells.txt": SHIELD,
             "srd_creatures.txt": OTHERS}
    paths = []
    for name, text in files.items():
        (tmp_path / name).write_text(text, encoding="utf-8")
        paths.append(tmp_path / name)
    c = FtsCorpus.from_files(paths, tmp_path / "fts.sqlite")
    yield c
    c.close()


def _q(template: str, passage: str = ABOLETH, seed: int = 0) -> raft.Question:
    return next(q for q in raft.new_questions(Passage(passage), seed) if q.template == template)


# ---------------------------------------------------------------------------
# Templates
# ---------------------------------------------------------------------------

def test_no_dev_template_is_generated():
    assert not set(raft.NEW_TEMPLATES) & set(TEMPLATE_COUNTS)
    assert not set(raft.EXISTING_TEMPLATES.values()) & set(TEMPLATE_COUNTS)
    generated = {q.template for p in (ABOLETH, GOBLIN, SHIELD) for q in raft.new_questions(Passage(p))}
    assert generated <= set(raft.NEW_TEMPLATES)


def test_monster_templates_read_their_field():
    qs = {q.template: q for q in raft.new_questions(Passage(ABOLETH))}
    assert qs["monster_size"].assistant == "The Aboleth is Large."
    assert qs["monster_hit_dice"].assistant == "The Aboleth's hit dice are 18d10+36."
    assert qs["monster_speed_mode"].assistant == "The Aboleth has a swim speed of 40 ft."
    assert qs["monster_sense"].assistant == "The Aboleth has darkvision out to 120 ft."
    assert qs["monster_skill"].assistant == "The Aboleth has a +12 bonus to History."  # never Perception
    assert qs["monster_damage_resistances"].assistant == "The Aboleth is resistant to cold."
    assert qs["monster_multiattack"].assistant == "The aboleth makes three tentacle attacks."
    assert all(q.needle in ABOLETH for q in qs.values())


def test_trait_sentences_that_answer_a_dev_field_are_skipped():
    trait = _q("monster_trait")
    assert trait.assistant == "The aboleth can breathe air and water."  # not Mucous Cloud's DC
    assert "Amphibious" in trait.user


def test_spell_templates():
    qs = {q.template: q for q in raft.new_questions(Passage(SHIELD))}
    assert qs["spell_concentration"].assistant == "No, Shield doesn't require concentration."
    assert qs["spell_ritual"].assistant == "No, Shield can't be cast as a ritual."
    assert "spell_higher_levels" not in qs


def test_phrasing_is_seeded():
    users = {seed: [q.user for q in raft.new_questions(Passage(ABOLETH), seed)] for seed in range(6)}
    assert users[0] == [q.user for q in raft.new_questions(Passage(ABOLETH), 0)]
    assert len({tuple(u) for u in users.values()}) > 1


def test_existing_rows_keep_their_text_and_get_a_template():
    rows = [{"user": "What is the challenge rating of the Aboleth?", "assistant": "The Aboleth is challenge rating 10.",
             "context": ABOLETH},
            {"user": "How long does Shield last?", "assistant": "Shield lasts 1 round.", "context": SHIELD}]
    qs = raft.existing_questions(rows)
    assert [(q.template, q.entity, q.kind) for q in qs] == [
        ("open5e_cr", "Aboleth", "monster"), ("open5e_duration", "Shield", "spell")]
    assert qs[0].user == rows[0]["user"] and qs[0].needle is None


# ---------------------------------------------------------------------------
# Contexts
# ---------------------------------------------------------------------------

def test_trim_to_tokens_keeps_whole_words():
    assert raft.trim_to_tokens("one two three four", 2, encode) == "one two"
    assert raft.trim_to_tokens("one two", 5, encode) == "one two"
    assert raft.trim_to_tokens("one two", 0, encode) == ""


def test_name_pattern_matches_whole_names_and_renamed_spells():
    assert raft._name_pattern("Arcanist's Magic Aura").search("# Nystul's Magic Aura")
    assert raft._name_pattern("Acid Arrow").search("Melf's Acid Arrow")
    assert not raft._name_pattern("Orc").search("Orcus")


def test_distractors_never_mention_the_entity_or_hold_the_answer(corpus):
    q = _q("monster_trait")
    others = raft.distractors(q, corpus)
    assert others and not any("aboleth" in d.lower() for d in others)
    assert not any(q.needle in d for d in others)


def test_gold_passage_comes_from_the_entitys_open5e_entry(corpus):
    assert raft.gold_passage(_q("monster_size"), corpus).startswith("# Aboleth")
    existing = raft.existing_questions([{"user": "What is the armor class of a Goblin?",
                                         "assistant": "A Goblin has an armor class of 15 (leather armor, shield).",
                                         "context": GOBLIN}])[0]
    assert raft.gold_passage(existing, corpus).startswith("# Goblin")


def test_positive_example_holds_the_answer_among_distractors(corpus, monkeypatch):
    monkeypatch.setattr(raft, "NEGATIVE_SHARE", 0.0)
    q = _q("monster_trait")
    ex, outcome = raft.build_example(q, corpus, encode)
    assert outcome in ("positive@1", "positive@2")
    assert ex["assistant"] == q.assistant and not ex["negative"]
    assert q.needle in ex["context"] and "# Aboleth" in ex["context"]
    assert len(ex["context"]) > len(raft.gold_passage(q, corpus))  # distractors too


def test_negative_example_abstains_over_distractors_only(corpus, monkeypatch):
    monkeypatch.setattr(raft, "NEGATIVE_SHARE", 1.0)
    q = _q("monster_trait")
    ex, outcome = raft.build_example(q, corpus, encode)
    assert outcome == "negative" and ex["negative"]
    assert ex["assistant"] == ABSTENTION_STRING
    assert "aboleth" not in ex["context"].lower() and q.needle not in ex["context"]


def test_example_fits_the_window(corpus, monkeypatch):
    monkeypatch.setattr(raft, "NEGATIVE_SHARE", 0.0)
    monkeypatch.setattr(raft, "MAX_SEQ_LEN", 80)
    q = _q("monster_size")
    ex, outcome = raft.build_example(q, corpus, encode)
    total = len(encode(ex["context"])) + len(encode(ex["user"])) + len(encode(ex["assistant"])) + raft.FRAME_TOKENS
    assert total <= 80
    assert q.needle in ex["context"]


def test_answer_cut_by_the_budget_moves_gold_first_or_drops(corpus, monkeypatch):
    monkeypatch.setattr(raft, "NEGATIVE_SHARE", 0.0)
    monkeypatch.setattr(raft, "MAX_SEQ_LEN", 30)
    q = _q("monster_multiattack")  # near the end of the Aboleth's entry
    ex, outcome = raft.build_example(q, corpus, encode)
    assert ex is None and outcome == "answer_cut"


def test_build_raft_data_is_deterministic_and_reports(corpus):
    qs = [q for p in (ABOLETH, GOBLIN, SHIELD) for q in raft.new_questions(Passage(p))]
    a, report = raft.build_raft_data(qs, corpus, encode)
    b, _ = raft.build_raft_data(qs, corpus, encode)
    assert a == b
    assert report["questions"] == len(qs) and report["examples"] == len(a)
    assert sum(report["outcomes"].values()) == len(qs)
    assert report["negatives"] == sum(ex["negative"] for ex in a)


# ---------------------------------------------------------------------------
# The build script's mix handling
# ---------------------------------------------------------------------------

def _load_script():
    path = Path(__file__).resolve().parents[2] / "scripts/finetune/build_raft_data.py"
    spec = importlib.util.spec_from_file_location("build_raft_data", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_split_mix_removes_exactly_the_open5e_rows_and_d8b_drops_forum_contexts():
    script = _load_script()
    qa = [{"user": "q1", "assistant": "a1", "context": "c1"}]
    mix = [{"user": "q1", "assistant": "a1", "context": "c1"},
           {"user": "forum", "assistant": "answer", "context": "another answer"}]
    rest, removed = script.split_mix(mix, qa)
    assert removed == 1 and rest == [mix[1]]
    assert script.without_context(rest) == [{"user": "forum", "assistant": "answer"}]


def test_overlap_check_normalizes_questions():
    script = _load_script()
    assert script.overlaps(["What is the AC of a Goblin?"], ["what is  the ac of a goblin?"]) == [
        "What is the AC of a Goblin?"]
    assert script.overlaps(["What size is the Goblin?"], ["What is the AC of a Goblin?"]) == []
