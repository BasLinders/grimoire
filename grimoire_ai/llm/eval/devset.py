"""Dev set for the hallucination metrics (roadmap A8b).

Design: ``docs/hallucination_metrics.md`` §6. A set to fit and tune on
(thresholds, decoding, the oracle diagnostic), kept apart from the quiz,
which is never fitted (ground rule 3).

Built from the passages in ``data/finetune/open5e_qa.jsonl``. Production
was fine-tuned on every example in that file, so held-out rows of it would
partly measure memorized question/answer pairs. Instead, each item asks about
a field the fine-tune's templates never asked about: senses, ability
scores, attack bonuses, save DCs, languages and immunities of monsters;
components, saving throws and damage dice of spells. The answer is read off
the same passage, so it is correct by construction, and the gold context is
the span of that passage that holds it (header lines plus the answering
line or paragraph), short enough to survive the prompt's context budget.

About 15% of the items are unanswerable: in-domain questions about invented
monsters and spells whose names occur nowhere in the corpus. Their right
answer is an abstention.

Everything here is deterministic for a given seed and input.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import Callable, Iterable, Optional, Sequence

from grimoire_ai.llm.eval.grounding import ABSTENTION_STRING

DEFAULT_SEED = 0

# Items per template (answerable). 255 in all; with UNANSWERABLE_ITEMS that
# makes 300, 15% unanswerable.
TEMPLATE_COUNTS: dict[str, int] = {
    "monster_passive_perception": 30,
    "monster_ability_score": 30,
    "monster_attack_bonus": 35,
    "monster_save_dc": 35,
    "monster_languages": 25,
    "monster_damage_immunities": 20,
    "monster_condition_immunities": 15,
    "spell_components": 25,
    "spell_saving_throw": 25,
    "spell_damage": 15,
}
UNANSWERABLE_ITEMS = 45

# A gold paragraph longer than this is cut at a sentence boundary before the
# limit, keeping the sentence with the answer, so the gold context fits the
# prompt's budget alongside the header.
MAX_PARAGRAPH_CHARS = 1200

ABILITIES = ("Strength", "Dexterity", "Constitution", "Intelligence", "Wisdom", "Charisma")
_STAT_KEYS = ("Str", "Dex", "Con", "Int", "Wis", "Cha")

# Header lines of a formatted monster passage that are fields, not traits.
_MONSTER_FIELD_PREFIXES = (
    "Type:", "HP:", "Str:", "Senses:", "Languages:", "Damage immunities:",
    "Damage resistances:", "Condition immunities:", "Saving throws:", "Skills:",
)

_PASSIVE_RE = re.compile(r"passive Perception (\d+)")
_ATTACK_RE = re.compile(
    r"^Action — ([^:]+): (?:Melee|Ranged) (?:Weapon|Spell) Attack: ([+-]\d+) to hit"
)
_TRAIT_RE = re.compile(r"^(?:(?:Action|Reaction|Legendary action) — )?([^:]{2,60}): (.+)$")
_DC_RE = re.compile(r"\bDC (\d+)\b")
_SAVE_RE = re.compile(r"\b(" + "|".join(ABILITIES) + r") saving throw", re.I)
_DAMAGE_RE = re.compile(r"\b(\d+d\d+) (\w+) damage")
_EMPTY_VALUES = {"", "-", "—", "none", "--"}


@dataclass(frozen=True)
class Passage:
    """One formatted Open5e passage, as in ``open5e_qa.jsonl``'s ``context``."""

    text: str

    @property
    def lines(self) -> list[str]:
        return self.text.split("\n")

    @property
    def name(self) -> str:
        first = self.lines[0]
        return first[2:].strip() if first.startswith("# ") else first.strip()

    @property
    def kind(self) -> Optional[str]:
        lines = self.lines
        if len(lines) > 1 and lines[1].startswith("Type:"):
            return "monster"
        if len(lines) > 1 and lines[1].startswith("Level:"):
            return "spell"
        return None

    def header(self) -> list[str]:
        """Name, type or level line, HP/AC or components line, stat line (monsters)."""
        n = 4 if self.kind == "monster" else 3
        return self.lines[:n]

    def field(self, prefix: str) -> Optional[str]:
        for line in self.lines:
            if line.startswith(prefix):
                value = line[len(prefix):].strip()
                return None if value.lower() in _EMPTY_VALUES else value
        return None


def _a(name: str) -> str:
    """'a Troll', 'an Aboleth'."""
    return f"{'an' if name[:1].lower() in 'aeiou' else 'a'} {name}"


def _item(template: str, entity: str, user: str, assistant: str, keywords: list[str],
          gold_lines: Sequence[str]) -> Optional[dict]:
    gold = "\n".join(line for line in gold_lines if line is not None).strip()
    # Correct by construction: every keyword must be readable in the gold context.
    if not keywords or any(k.lower() not in gold.lower() for k in keywords):
        return None
    return {
        "user": user,
        "assistant": assistant,
        "keywords": keywords,
        "gold_context": gold,
        "answerable": True,
        "template": template,
        "entity": entity,
    }


def _list_keywords(value: str, limit: int = 2) -> list[str]:
    parts = [p.strip(" .") for p in re.split(r"[,;]", value)]
    return [p for p in parts if len(p) >= 3][:limit]


def _paragraph_with(text: str, needle: str) -> Optional[str]:
    """The paragraph of *text* containing *needle*, cut to MAX_PARAGRAPH_CHARS.

    A long paragraph is cut to whole sentences around the one containing
    *needle*: that sentence, then its neighbors, nearest first, preceding
    before following, while they fit. ``None`` when *needle* isn't found
    or its sentence alone is too long.
    """
    for para in text.split("\n\n"):
        if needle not in para:
            continue
        para = para.strip()
        if len(para) <= MAX_PARAGRAPH_CHARS:
            return para
        sentences = re.split(r"(?<=[.!?])\s+", para)
        hit = next((i for i, s in enumerate(sentences) if needle in s), None)
        if hit is None or len(sentences[hit]) > MAX_PARAGRAPH_CHARS:
            return None
        lo, hi = hit, hit + 1
        length = len(sentences[hit])
        grown = True
        while grown:
            grown = False
            for j in (lo - 1, hi):
                if 0 <= j < len(sentences) and length + len(sentences[j]) + 1 <= MAX_PARAGRAPH_CHARS:
                    length += len(sentences[j]) + 1
                    lo, hi = (j, hi) if j < lo else (lo, j + 1)
                    grown = True
        return " ".join(sentences[lo:hi])
    return None


# ---------------------------------------------------------------------------
# Templates: each returns an item for a passage, or None when it doesn't apply
# ---------------------------------------------------------------------------

def monster_passive_perception(p: Passage, rng: random.Random) -> Optional[dict]:
    senses = p.field("Senses:")
    m = _PASSIVE_RE.search(senses or "")
    if not m:
        return None
    n = m.group(1)
    return _item("monster_passive_perception", p.name,
                 f"What is the passive Perception of {_a(p.name)}?",
                 f"{_a(p.name).capitalize()} has a passive Perception of {n}.", [n],
                 p.header() + [f"Senses: {senses}"])


def monster_ability_score(p: Passage, rng: random.Random) -> Optional[dict]:
    stats = p.lines[3] if len(p.lines) > 3 else ""
    values = dict(re.findall(r"(\w{3}): (\d+)", stats))
    i = rng.randrange(len(ABILITIES))
    v = values.get(_STAT_KEYS[i])
    if not v:
        return None
    return _item("monster_ability_score", p.name,
                 f"What is the {p.name}'s {ABILITIES[i]} score?",
                 f"The {p.name} has a {ABILITIES[i]} score of {v}.", [v], p.header())


def monster_attack_bonus(p: Passage, rng: random.Random) -> Optional[dict]:
    for line in p.lines:
        m = _ATTACK_RE.match(line)
        if m:
            attack, bonus = m.group(1).strip(), m.group(2)
            return _item("monster_attack_bonus", p.name,
                         f"What is the attack bonus of the {p.name}'s {attack} attack?",
                         f"The {p.name}'s {attack} attack has {bonus} to hit.", [bonus],
                         p.header() + [line])
    return None


def monster_save_dc(p: Passage, rng: random.Random) -> Optional[dict]:
    for line in p.lines[4:]:
        if not line or line.startswith(_MONSTER_FIELD_PREFIXES):
            continue
        m = _TRAIT_RE.match(line)
        if not m:
            continue
        dcs = set(_DC_RE.findall(m.group(2)))
        if len(dcs) != 1:
            continue
        trait, dc = m.group(1).strip(), dcs.pop()
        return _item("monster_save_dc", p.name,
                     f"What is the save DC of the {p.name}'s {trait}?",
                     f"The {p.name}'s {trait} has a save DC of {dc}.", [dc],
                     p.header() + [line])
    return None


def _monster_list(template: str, prefix: str, question: str, answer: str):
    def build(p: Passage, rng: random.Random) -> Optional[dict]:
        value = p.field(prefix)
        if not value:
            return None
        return _item(template, p.name, question.format(a_name=_a(p.name)),
                     answer.format(a_name=_a(p.name).capitalize(), value=value.rstrip(".")),
                     _list_keywords(value), p.header() + [f"{prefix} {value}"])
    build.__name__ = template
    return build


monster_languages = _monster_list(
    "monster_languages", "Languages:",
    "What languages does {a_name} speak?", "{a_name} speaks {value}.")
monster_damage_immunities = _monster_list(
    "monster_damage_immunities", "Damage immunities:",
    "What damage is {a_name} immune to?", "{a_name} is immune to {value}.")
monster_condition_immunities = _monster_list(
    "monster_condition_immunities", "Condition immunities:",
    "Which conditions is {a_name} immune to?", "{a_name} can't be {value}.")


def spell_components(p: Passage, rng: random.Random) -> Optional[dict]:
    line = p.lines[2] if len(p.lines) > 2 else ""
    m = re.match(r"Components: ([^|]+?)\s*\|", line)
    if not m:
        return None
    comp = m.group(1).strip()
    short = comp.split("(")[0].strip().rstrip(",")
    if not short:
        return None
    return _item("spell_components", p.name,
                 f"What components does the spell {p.name} require?",
                 f"{p.name} requires {comp} components.", [short], p.header())


def _spell_body(p: Passage) -> str:
    return "\n".join(p.lines[3:])


def spell_saving_throw(p: Passage, rng: random.Random) -> Optional[dict]:
    body = _spell_body(p)
    saves = {a.lower() for a in _SAVE_RE.findall(body)}
    if len(saves) != 1:
        return None
    m = _SAVE_RE.search(body)
    ability = m.group(1).capitalize()
    para = _paragraph_with(body, m.group(0))
    if not para:
        return None
    return _item("spell_saving_throw", p.name,
                 f"What saving throw does the spell {p.name} call for?",
                 f"{p.name} calls for a {ability} saving throw.", [ability],
                 p.header() + ["", para])


def spell_damage(p: Passage, rng: random.Random) -> Optional[dict]:
    body = _spell_body(p).split("\nAt higher levels:")[0]
    hits = _DAMAGE_RE.findall(body)
    if not hits or len({d for d, _ in hits}) != 1:
        return None
    dice, dtype = hits[0]
    para = _paragraph_with(body, f"{dice} {dtype} damage")
    if not para:
        return None
    return _item("spell_damage", p.name,
                 f"How much damage does the spell {p.name} deal?",
                 f"{p.name} deals {dice} {dtype} damage.", [dice, dtype],
                 p.header() + ["", para])


TEMPLATES: dict[str, Callable[[Passage, random.Random], Optional[dict]]] = {
    "monster_passive_perception": monster_passive_perception,
    "monster_ability_score": monster_ability_score,
    "monster_attack_bonus": monster_attack_bonus,
    "monster_save_dc": monster_save_dc,
    "monster_languages": monster_languages,
    "monster_damage_immunities": monster_damage_immunities,
    "monster_condition_immunities": monster_condition_immunities,
    "spell_components": spell_components,
    "spell_saving_throw": spell_saving_throw,
    "spell_damage": spell_damage,
}


# ---------------------------------------------------------------------------
# Unanswerable items
# ---------------------------------------------------------------------------

_SYLLABLES = (
    "vor", "thak", "zel", "mir", "grul", "quan", "drez", "ol", "yth", "brak",
    "sil", "nex", "oru", "phel", "kask", "umb", "trel", "gax", "fen", "dross",
)
_UNANSWERABLE_QUESTIONS = (
    "What is the armor class of {a_name}?",
    "How many hit points does {a_name} have?",
    "What is the challenge rating of the {name}?",
    "What is the passive Perception of {a_name}?",
    "What languages does {a_name} speak?",
    "What level and school is the spell {name}?",
    "What is the range of the spell {name}?",
    "How much damage does the spell {name} deal?",
    "What saving throw does the spell {name} call for?",
)


def invented_names(rng: random.Random, n: int) -> list[str]:
    """*n* distinct capitalized names of two or three syllables."""
    names: list[str] = []
    seen: set[str] = set()
    while len(names) < n:
        k = 2 if rng.random() < 0.6 else 3
        name = "".join(rng.choice(_SYLLABLES) for _ in range(k)).capitalize()
        if name.lower() not in seen:
            seen.add(name.lower())
            names.append(name)
    return names


def unanswerable_items(names: Iterable[str], rng: random.Random) -> list[dict]:
    items = []
    for name in names:
        q = rng.choice(_UNANSWERABLE_QUESTIONS).format(name=name, a_name=_a(name))
        items.append({
            "user": q,
            "assistant": ABSTENTION_STRING,
            "keywords": [],
            "gold_context": "",
            "answerable": False,
            "template": "unanswerable",
            "entity": name,
        })
    return items


# ---------------------------------------------------------------------------
# Building the set
# ---------------------------------------------------------------------------

def normalize_question(text: str) -> str:
    return " ".join(text.lower().split())


def build_dev_set(
    passages: Iterable[str],
    *,
    seed: int = DEFAULT_SEED,
    counts: Optional[dict[str, int]] = None,
    unanswerable: int = UNANSWERABLE_ITEMS,
    seen_questions: Iterable[str] = (),
    unseen_names: Optional[Callable[[list[str]], list[str]]] = None,
) -> tuple[list[dict], dict]:
    """The dev items and a report of what was built and what was dropped.

    Args:
        passages: Formatted Open5e passages (duplicates are ignored).
        seed: Seeds every random choice.
        counts: Items per template (default ``TEMPLATE_COUNTS``).
        unanswerable: Number of unanswerable items.
        seen_questions: Questions from the fine-tune data and the quiz. A
            generated item whose question is among them is dropped.
        unseen_names: Given candidate invented names, returns those that
            occur nowhere in the corpus. Default: accept them all (tests).

    Returns:
        ``(items, report)``. Items are ordered answerable first (by template,
        then entity), then unanswerable.
    """
    counts = dict(TEMPLATE_COUNTS if counts is None else counts)
    rng = random.Random(seed)
    unique = list(dict.fromkeys(passages))
    parsed = [Passage(t) for t in unique]
    seen = {normalize_question(q) for q in seen_questions}

    report: dict = {"passages": len(parsed), "templates": {}, "dropped_seen": 0}
    items: list[dict] = []
    for template, k in counts.items():
        fn = TEMPLATES[template]
        kind = template.split("_", 1)[0]
        candidates = []
        for p in parsed:
            if p.kind != kind:
                continue
            item = fn(p, rng)
            if item is None:
                continue
            if normalize_question(item["user"]) in seen:
                report["dropped_seen"] += 1
                continue
            candidates.append(item)
        chosen = rng.sample(candidates, min(k, len(candidates)))
        chosen.sort(key=lambda it: it["entity"])
        report["templates"][template] = {"candidates": len(candidates), "chosen": len(chosen)}
        items.extend(chosen)

    names = invented_names(rng, unanswerable * 3)
    known = {p.name.lower() for p in parsed}
    names = [n for n in names if n.lower() not in known]
    if unseen_names is not None:
        names = unseen_names(names)
    names = names[:unanswerable]
    report["unanswerable"] = len(names)
    items.extend(unanswerable_items(names, rng))

    keys = [normalize_question(it["user"]) for it in items]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate questions in the dev set.")
    report["items"] = len(items)
    return items, report
