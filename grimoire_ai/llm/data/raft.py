"""Retrieval-shaped fine-tune examples from the Open5e passages (roadmap D8a).

Design: ``docs/raft_data.md``. Each question about a monster or spell gets
a context built the way inference builds one: the gold passage (the
``fts5`` chunk of the entity's Open5e entry that holds the answer) at
position 1 or 2 among passages the ``fts5`` retriever returns for the
question, joined with a space as ``PromptBuilder`` joins them, and trimmed
so the whole example fits the fine-tune's 512-token window. About 17% of
the questions instead get distractors only, with the abstention string as
their target: the passage doesn't say.

Questions come from two places:

- ``open5e_qa.jsonl``'s ten templates, whose questions and answers are kept
  as they are; only their context changes.
- New field templates (``NEW_TEMPLATES``), several phrasings each, whose
  answer restates one field of the passage and nothing more. The dev set's
  ten templates (``devset.TEMPLATE_COUNTS``) are never generated, so the
  dev set keeps measuring whether the model reads a field it wasn't asked
  about in training.

Everything here is deterministic for a given seed and input.
"""

from __future__ import annotations

import ast
import hashlib
import random
import re
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Iterable, Optional, Sequence

from grimoire_ai.llm.eval.devset import TEMPLATE_COUNTS as DEV_TEMPLATES
from grimoire_ai.llm.eval.devset import Passage
from grimoire_ai.llm.eval.grounding import ABSTENTION_STRING, content_words, numbers_and_dice

if TYPE_CHECKING:
    from grimoire_ai.corpus.fts import FtsCorpus

DEFAULT_SEED = 0

#: The fine-tune's sequence length (``finetune_saga.py --max-seq-len``).
MAX_SEQ_LEN = 512

#: Framing tokens around context, question and answer: BOS, SEP, SEP, USR, AST, EOS.
FRAME_TOKENS = 6

#: Share of questions that get distractors only (``docs/raft_data.md`` §3.1).
NEGATIVE_SHARE = 0.17

#: Passages per context before the trim: the gold passage and two distractors.
PASSAGES_PER_CONTEXT = 3

#: Results drawn from the retriever before same-entity passages are removed.
DISTRACTOR_POOL = 12

#: The corpus file (stem) each kind's gold passage comes from.
GOLD_SOURCES = {"monster": "open5e_monsters", "spell": "open5e_spells"}

#: ``open5e_qa.jsonl``'s templates, by question prefix.
EXISTING_TEMPLATES: dict[str, str] = {
    "What is the challenge rating": "open5e_cr",
    "How many hit points": "open5e_hp",
    "What is the armor class": "open5e_ac",
    "What type of creature": "open5e_type",
    "How fast can": "open5e_speed",
    "What level and school": "open5e_level_school",
    "How long does it take": "open5e_casting_time",
    "What is the range": "open5e_range",
    "How long does": "open5e_duration",
    "What does": "open5e_effect",
}

# Sentences that would answer a dev-set template (save DC, attack bonus,
# damage dice, saving throws, passive Perception) are never a target.
_DEV_FIELD_RE = re.compile(r"\bDC \d+|to hit|saving throw|passive Perception|\d+d\d+", re.I)
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
_SENSE_RE = re.compile(r"\b(darkvision|blindsight|tremorsense|truesight) (\d+) ft")
_HIT_DICE_RE = re.compile(r"^\d+ \(([^)]*\d+d\d+[^)]*)\)")
_TRAIT_RE = re.compile(r"^([^:—]{2,60}): (.+)$")
_NOT_TRAITS = re.compile(r"^(?:At will|Cantrips|\d)", re.I)
_FIELD_PREFIXES = (
    "Type:", "HP:", "Str:", "Senses:", "Languages:", "Damage immunities:", "Damage resistances:",
    "Damage vulnerabilities:", "Condition immunities:", "Saving throws:", "Skills:",
    "Action", "Reaction", "Legendary action",
)
_SPEED_VERBS = ("fly", "swim", "climb", "burrow")


@dataclass(frozen=True)
class Question:
    """One question about one passage, with the answer read off it."""

    template: str
    entity: str
    kind: str
    user: str
    assistant: str
    #: A string the gold context must contain for the answer to be readable;
    #: ``None`` for ``open5e_qa`` rows, which are checked by token support instead.
    needle: Optional[str] = None


# ---------------------------------------------------------------------------
# New templates
# ---------------------------------------------------------------------------

def _pipe_fields(line: str) -> dict[str, str]:
    out = {}
    for part in line.split(" | "):
        key, sep, value = part.partition(": ")
        if sep:
            out[key.strip()] = value.strip()
    return out


def _first_sentence(text: str, max_chars: int = 300) -> Optional[str]:
    sentence = _SENTENCE_RE.split(text.strip(), maxsplit=1)[0].strip()
    if not 10 <= len(sentence) <= max_chars or _DEV_FIELD_RE.search(sentence):
        return None
    return sentence


def _literal(value: Optional[str]) -> dict:
    try:
        parsed = ast.literal_eval(value) if value else {}
    except (ValueError, SyntaxError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _skill_name(key: str) -> str:
    return " ".join(w if w == "of" else w.capitalize() for w in key.replace("_", " ").split())


def _monster_questions(p: Passage, rng: random.Random) -> Iterable[tuple]:
    """(template, phrasings, answer, needle) for each new monster template that applies."""
    e = p.name
    f1, f2 = _pipe_fields(p.lines[1]), _pipe_fields(p.lines[2])

    if f1.get("Size"):
        yield ("monster_size", [f"What size is the {e}?", f"How big is the {e}?",
                                f"What size category is the {e}?"],
               f"The {e} is {f1['Size']}.", f"Size: {f1['Size']}")
    if f1.get("Alignment"):
        yield ("monster_alignment", [f"What is the {e}'s alignment?", f"What alignment is the {e}?"],
               f"The {e}'s alignment is {f1['Alignment']}.", f"Alignment: {f1['Alignment']}")
    m = _HIT_DICE_RE.match(f2.get("HP", ""))
    if m:
        yield ("monster_hit_dice", [f"What are the {e}'s hit dice?", f"What hit dice does the {e} have?"],
               f"The {e}'s hit dice are {m.group(1)}.", f"({m.group(1)})")

    speed = _literal(f2.get("Speed"))
    modes = [k for k in _SPEED_VERBS if isinstance(speed.get(k), int) and not isinstance(speed.get(k), bool)]
    if modes:
        mode = rng.choice(modes)
        yield ("monster_speed_mode", [f"How fast can the {e} {mode}?", f"What is the {e}'s {mode} speed?"],
               f"The {e} has a {mode} speed of {speed[mode]} ft.", f"'{mode}': {speed[mode]}")

    senses = _SENSE_RE.findall(p.field("Senses:") or "")
    if senses:
        sense, rng_ft = rng.choice(senses)
        yield ("monster_sense", [f"What is the range of the {e}'s {sense}?",
                                 f"How far does the {e}'s {sense} reach?"],
               f"The {e} has {sense} out to {rng_ft} ft.", f"{sense} {rng_ft} ft")

    skills = {k: v for k, v in _literal(p.field("Skills:")).items()
              if k != "perception" and isinstance(v, int) and not isinstance(v, bool)}
    if skills:
        key = rng.choice(sorted(skills))
        name, bonus = _skill_name(key), skills[key]
        yield ("monster_skill", [f"What is the {e}'s {name} bonus?",
                                 f"What bonus does the {e} have on {name} checks?"],
               f"The {e} has a {bonus:+d} bonus to {name}.", f"'{key}': {bonus}")

    resist = p.field("Damage resistances:")
    if resist:
        yield ("monster_damage_resistances", [f"What damage is the {e} resistant to?",
                                              f"Which damage types does the {e} resist?",
                                              f"What are the {e}'s damage resistances?"],
               f"The {e} is resistant to {resist}.", resist)

    traits = []
    for line in p.lines[3:]:
        mt = _TRAIT_RE.match(line)
        if mt and not line.startswith(_FIELD_PREFIXES) and not _NOT_TRAITS.match(mt.group(1)):
            sentence = _first_sentence(mt.group(2))
            if sentence:
                traits.append((mt.group(1).strip(), sentence))
    if traits:
        name, sentence = rng.choice(traits)
        yield ("monster_trait", [f"What does the {e}'s {name} trait do?", f"What is the {e}'s {name} ability?"],
               sentence, sentence)

    for line in p.lines:
        if line.startswith("Action — Multiattack: "):
            sentence = _first_sentence(line[len("Action — Multiattack: "):])
            if sentence:
                yield ("monster_multiattack", [f"What does the {e} do with Multiattack?",
                                               f"What attacks does the {e} make with Multiattack?"],
                       sentence, sentence)
            break


def _spell_questions(p: Passage, rng: random.Random) -> Iterable[tuple]:
    s = p.name
    f2 = _pipe_fields(p.lines[2])
    conc = f2.get("Concentration", "").lower()
    if conc in ("yes", "no"):
        yield ("spell_concentration", [f"Does {s} require concentration?", f"Is {s} a concentration spell?"],
               f"Yes, {s} requires concentration." if conc == "yes" else f"No, {s} doesn't require concentration.",
               f"Concentration: {f2['Concentration']}")
    ritual = f2.get("Ritual", "").lower()
    if ritual in ("yes", "no"):
        yield ("spell_ritual", [f"Can {s} be cast as a ritual?", f"Is {s} a ritual spell?"],
               f"Yes, {s} can be cast as a ritual." if ritual == "yes" else f"No, {s} can't be cast as a ritual.",
               f"Ritual: {f2['Ritual']}")
    for line in p.lines:
        if line.startswith("At higher levels: "):
            sentence = _first_sentence(line[len("At higher levels: "):])
            if sentence:
                yield ("spell_higher_levels", [f"What happens when {s} is cast with a higher-level spell slot?",
                                               f"How does {s} scale at higher levels?"],
                       sentence, sentence)
            break


#: Templates this module generates; disjoint from the dev set's by construction (tested).
NEW_TEMPLATES = (
    "monster_size", "monster_alignment", "monster_hit_dice", "monster_speed_mode", "monster_sense",
    "monster_skill", "monster_damage_resistances", "monster_trait", "monster_multiattack",
    "spell_concentration", "spell_ritual", "spell_higher_levels",
)
assert not set(NEW_TEMPLATES) & set(DEV_TEMPLATES), "a dev-set template would leak into training"
assert not set(EXISTING_TEMPLATES.values()) & set(DEV_TEMPLATES)


def _rng(seed: int, *parts: str) -> random.Random:
    digest = hashlib.sha256(":".join((str(seed), *parts)).encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def new_questions(p: Passage, seed: int = DEFAULT_SEED) -> list[Question]:
    """The new-template questions for passage *p*: one phrasing each, chosen by seed."""
    if p.kind == "monster":
        gen = _monster_questions
    elif p.kind == "spell":
        gen = _spell_questions
    else:
        return []
    out = []
    for template, phrasings, answer, needle in gen(p, _rng(seed, "fields", p.name)):
        if needle not in p.text:  # correct by construction
            continue
        user = _rng(seed, "phrase", template, p.name).choice(phrasings)
        out.append(Question(template, p.name, p.kind, user, answer, needle))
    return out


def existing_questions(rows: Iterable[dict]) -> list[Question]:
    """``open5e_qa.jsonl`` rows as questions, their text unchanged."""
    out = []
    for row in rows:
        p = Passage(row["context"])
        if p.kind is None:
            continue
        template = next((t for prefix, t in EXISTING_TEMPLATES.items() if row["user"].startswith(prefix)),
                        "open5e_other")
        out.append(Question(template, p.name, p.kind, row["user"], row["assistant"]))
    return out


# ---------------------------------------------------------------------------
# Contexts
# ---------------------------------------------------------------------------

def _support(answer: str, text: str) -> int:
    """How many of the answer's numbers and content words *text* contains."""
    have = set(numbers_and_dice(text)) | set(content_words(text))
    want = set(numbers_and_dice(answer)) | set(content_words(answer))
    return len(want & have)


def readable(q: Question, context: str, gold: str) -> bool:
    """Whether *context* still holds what the gold passage gives for *q*'s answer."""
    if q.needle is not None:
        return q.needle in context
    return _support(q.assistant, context) >= _support(q.assistant, gold)


def trim_to_tokens(text: str, budget: int, encode: Callable[[str], list[int]]) -> str:
    """The longest whole-word prefix of *text* that encodes to at most *budget* tokens."""
    if budget <= 0:
        return ""
    if len(encode(text)) <= budget:
        return text
    cuts = [m.start() for m in re.finditer(r"\s+", text)]
    lo, hi, best = 0, len(cuts) - 1, ""
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = text[: cuts[mid]].rstrip()
        if len(encode(candidate)) <= budget:
            best, lo = candidate, mid + 1
        else:
            hi = mid - 1
    return best


def gold_passage(q: Question, corpus: "FtsCorpus") -> Optional[str]:
    """The chunk of the entity's Open5e entry that holds *q*'s answer, or None."""
    chunks = [c.excerpt or "" for c in corpus.chunks(q.entity, GOLD_SOURCES[q.kind])]
    if q.needle is not None:
        return next((c for c in chunks if q.needle in c), None)
    if not chunks:
        return None
    best = max(chunks, key=lambda c: _support(q.assistant, c))  # first of the best
    want_numbers = set(numbers_and_dice(q.assistant))
    return best if want_numbers <= set(numbers_and_dice(best)) else None


def _name_pattern(entity: str) -> re.Pattern:
    """Matches *entity* by name, also without a leading possessive.

    The SRD renamed spells named after characters ("Nystul's Magic Aura" is
    "Arcanist's Magic Aura", "Melf's Acid Arrow" is "Acid Arrow"), so a
    passage about the other name answers the same question.
    """
    names = {entity}
    m = re.match(r"^[\w-]+'s (.+)$", entity)
    if m:
        names.add(m.group(1))
    alternatives = "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True))
    return re.compile(r"(?<!\w)(?:" + alternatives + r")(?!\w)", re.I)


def distractors(q: Question, corpus: "FtsCorpus", pool: int = DISTRACTOR_POOL) -> list[str]:
    """Retrieved passages for *q* that don't mention its entity by name, best first.

    The name is matched as a whole word, also without a leading possessive
    (``_name_pattern``).

    A passage that contains the answer's needle is left out too: a negative
    whose context answers the question would teach the wrong abstention.
    """
    name = _name_pattern(q.entity)
    return [
        r.excerpt for r in corpus.query(q.user, top_k=pool)
        if r.excerpt and not name.search(r.excerpt) and (q.needle is None or q.needle not in r.excerpt)
    ]


def build_example(
    q: Question, corpus: "FtsCorpus", encode: Callable[[str], list[int]], seed: int = DEFAULT_SEED,
) -> tuple[Optional[dict], str]:
    """One training example for *q*, and its outcome (a ``Counter`` key for the report).

    Outcomes: ``positive@1``, ``positive@2``, ``negative``, or why it was
    dropped: ``no_gold``, ``no_distractor``, ``answer_cut``.
    """
    rng = _rng(seed, "example", q.user)
    negative = rng.random() < NEGATIVE_SHARE
    target = ABSTENTION_STRING if negative else q.assistant
    budget = MAX_SEQ_LEN - FRAME_TOKENS - len(encode(q.user)) - len(encode(target))
    others = distractors(q, corpus)

    if negative:
        if not others:
            return None, "no_distractor"
        context = trim_to_tokens(" ".join(others[:PASSAGES_PER_CONTEXT]), budget, encode)
        outcome = "negative"
    else:
        gold = gold_passage(q, corpus)
        if gold is None:
            return None, "no_gold"
        first = rng.choice((0, 1)) if others else 0
        context, outcome = "", "answer_cut"
        for position in dict.fromkeys((first, 0)):  # fall back to the gold passage first
            parts = others[: PASSAGES_PER_CONTEXT - 1]
            parts.insert(position, gold)
            candidate = trim_to_tokens(" ".join(parts), budget, encode)
            if readable(q, candidate, gold):
                context, outcome = candidate, f"positive@{position + 1}"
                break
        if not context:
            return None, "answer_cut"

    return {
        "user": q.user,
        "assistant": target,
        "context": context,
        "template": q.template,
        "entity": q.entity,
        "negative": negative,
    }, outcome


def build_raft_data(
    questions: Sequence[Question], corpus: "FtsCorpus", encode: Callable[[str], list[int]],
    seed: int = DEFAULT_SEED,
) -> tuple[list[dict], dict]:
    """Examples for every question, and a report of counts by template and outcome."""
    examples, outcomes, templates = [], Counter(), Counter()
    for q in questions:
        ex, outcome = build_example(q, corpus, encode, seed)
        outcomes[outcome] += 1
        if ex is not None:
            examples.append(ex)
            templates[ex["template"]] += 1
    lengths = sorted(len(encode(ex["context"])) for ex in examples)
    report = {
        "questions": len(questions),
        "examples": len(examples),
        "negatives": sum(ex["negative"] for ex in examples),
        "outcomes": dict(sorted(outcomes.items())),
        "templates": dict(sorted(templates.items())),
        "context_tokens": {
            "p50": lengths[len(lengths) // 2] if lengths else 0,
            "max": lengths[-1] if lengths else 0,
        },
    }
    return examples, report
