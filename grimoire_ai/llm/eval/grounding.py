"""Hallucination metrics for the baseline suite (roadmap A8).

Design: ``docs/hallucination_metrics.md``. Every function here is
deterministic and works on text alone: the response, the context that was
injected into the prompt, the question and the gold answer. No model and no
judge. So the metrics can be recomputed from a baseline file's stored
responses and contexts.

Per response:

- **Supported-token rate**: the share of the response's content tokens
  (numbers, dice expressions, stemmed words that are not stopwords) that
  also occur in the injected context. Tokens that already occur in the
  question don't count. Low means the model is inventing.
- **Number/dice precision**: of the numbers and dice expressions in the
  response (minus the question's own), the share that occur in the context
  or the gold answer.
- **Fabricated citations**: page references and "(emphasis mine)" framings
  that don't occur in the context.
- **Abstention**: a short response that opens with an abstention phrase and
  states no number or dice expression (see ``is_abstention``).

Per quiz item, with the pass/fail verdict and whether the item is
answerable: one of ``correct_answer``, ``correct_abstain``, ``wrong_answer``
or ``wrong_abstain``. The headline hallucination number is the
``wrong_answer`` rate.
"""

from __future__ import annotations

import re
from typing import Iterable, Optional, Sequence

from grimoire_ai.corpus.stemmer import GrimoireStemmer

# The fixed reply that abstention on weak retrieval (roadmap C7) will return.
ABSTENTION_STRING = "I can't find that in my sources."

# A response counts as an abstention when it opens with one of these
# (case-insensitive, straight or curly apostrophe), the phrase isn't followed by
# "if" or "whether", it states no number, and it is at most
# ABSTENTION_MAX_WORDS long. The last three keep forum openers ("I don't know
# if this helps, but ...", followed by an answer) from counting: on production's
# stored quiz answers every match of the bare prefixes was one of those.
ABSTENTION_MAX_WORDS = 25
_NOT_ABSTENTION_AFTER = ("if", "whether")
ABSTENTION_PREFIXES = (
    "i can't find",
    "i cannot find",
    "i couldn't find",
    "i could not find",
    "i don't know",
    "i do not know",
    "i'm not sure",
    "i am not sure",
    "i don't have",
    "i do not have",
    "my sources don't",
    "my sources do not",
)

# Upper bounds (inclusive) of the answer-length buckets, in words.
LENGTH_BUCKETS: tuple[tuple[str, Optional[int]], ...] = (
    ("<=16", 16),
    ("17-32", 32),
    (">32", None),
)

OUTCOMES = ("correct_answer", "correct_abstain", "wrong_answer", "wrong_abstain")

_DICE_RE = re.compile(r"(?<![\w.])(\d*)[dD](\d+)(?!\w)")
_NUMBER_RE = re.compile(r"(?<![\w.])[+-]?\d{1,3}(?:,\d{3})+(?![\d])|(?<![\w.])[+-]?\d+(?:[./]\d+)?")
_WORD_RE = re.compile(r"[A-Za-z][A-Za-z']*")
_WORDS_FOR_LENGTH_RE = re.compile(r"\S+")

_CITATION_RES = (
    re.compile(r"\b(?:PHB|DMG|MM|XGtE|XGE|TCoE|TCE|VGtM|MToF|SCAG)\s*,?\s*(?:p\.|pp\.|pg\.?|page)\s*\d+", re.I),
    re.compile(r"\b(?:p\.|pp\.|pg\.)\s*\d+", re.I),
    re.compile(r"\bpages?\s+\d+", re.I),
    re.compile(r"\(\s*emphasis\s+(?:mine|added)\s*\)", re.I),
)

# Function words and very common verbs. Checked on the lowercase surface form
# before stemming. Without a part-of-speech tagger, "content token" means any
# other word of three or more letters, plus two-letter acronyms (AC, HP, CR).
STOPWORDS = frozenset("""
a about above after again against all also am an and any are aren't as at be because been
before being below between both but by can can't cannot could couldn't did didn't do does
doesn't doing don't down during each either else even ever every few for from further get
gets getting got had hadn't has hasn't have haven't having he he's her here here's hers
herself him himself his how how's however i i'd i'll i'm i've if in into is isn't it it's
its itself just let's like make makes many may me might more most much must mustn't my
myself need no nor not now of off on once one only or other ought our ours ourselves out
over own per quite rather really same says see shall shan't she she'd she'll she's should
shouldn't since so some such than that that's the their theirs them themselves then there
there's these they they'd they'll they're they've this those though through thus to too
under until up upon us use used uses using very was wasn't way we we'd we'll we're we've
well were weren't what what's when when's where where's whether which while who who's whom
why why's will with within without won't would wouldn't yes yet you you'd you'll you're
you've your yours yourself yourselves
""".split())

_stemmer = GrimoireStemmer()


# ---------------------------------------------------------------------------
# Tokens
# ---------------------------------------------------------------------------

def _normalize_number(text: str) -> str:
    text = text.replace(",", "")
    return text[1:] if text.startswith("+") else text


def numbers_and_dice(text: str) -> list[str]:
    """Dice expressions (``"2d6"``, ``"d20"`` as ``"1d20"``) and numbers, in order.

    A leading ``+`` is dropped (``"+3"`` and ``"3"`` are the same claim), a
    ``-`` is kept, thousands separators are removed. A dice expression's
    modifier (``"2d6 + 3"``) is a separate number.
    """
    out: list[str] = []
    spans: list[tuple[int, int]] = []
    for m in _DICE_RE.finditer(text):
        out.append(f"{int(m.group(1)) if m.group(1) else 1}d{int(m.group(2))}")
        spans.append(m.span())
    masked = list(text)
    for start, end in spans:
        masked[start:end] = " " * (end - start)
    for m in _NUMBER_RE.finditer("".join(masked)):
        out.append(_normalize_number(m.group(0)))
    return out


def content_words(text: str) -> list[str]:
    """Stems of the words that carry content: not stopwords, three letters or
    more, or an all-caps acronym of two letters or more."""
    out: list[str] = []
    for m in _WORD_RE.finditer(text.replace("\u2019", "'")):
        word = m.group(0).strip("'")
        if word.lower().endswith("'s"):
            word = word[:-2]
        if not word or word.lower() in STOPWORDS:
            continue
        if len(word) >= 3 or (len(word) >= 2 and word.isupper()):
            out.append(_stemmer.stem(word))
    return out


def content_tokens(text: str) -> list[str]:
    """Numbers, dice expressions and content-word stems of *text*."""
    return numbers_and_dice(text) + content_words(text)


def word_count(text: str) -> int:
    return len(_WORDS_FOR_LENGTH_RE.findall(text))


def length_bucket(words: int) -> str:
    for name, upper in LENGTH_BUCKETS:
        if upper is None or words <= upper:
            return name
    return LENGTH_BUCKETS[-1][0]


# ---------------------------------------------------------------------------
# Per response
# ---------------------------------------------------------------------------

def fabricated_citations(response: str, context: str = "") -> list[str]:
    """Citation-like spans in *response* that don't occur in *context*."""
    ctx = " ".join(context.lower().split())
    found: list[str] = []
    taken: list[tuple[int, int]] = []
    for pattern in _CITATION_RES:
        for m in pattern.finditer(response):
            if any(m.start() < e and s < m.end() for s, e in taken):
                continue        # already counted under a more specific pattern
            taken.append(m.span())
            if " ".join(m.group(0).lower().split()) not in ctx:
                found.append(m.group(0))
    return found


def is_abstention(response: str) -> bool:
    """True when *response* is a short refusal to answer.

    It opens with an abstention phrase not followed by "if"/"whether", states
    no number or dice expression and has at most ``ABSTENTION_MAX_WORDS`` words.
    """
    text = " ".join(response.replace("\u2019", "'").lower().split())
    prefix = next((p for p in ABSTENTION_PREFIXES if text.startswith(p)), None)
    if prefix is None or word_count(text) > ABSTENTION_MAX_WORDS:
        return False
    rest = text[len(prefix):].split()
    if rest and rest[0].strip(",.;:") in _NOT_ABSTENTION_AFTER:
        return False
    return not numbers_and_dice(response)


def score_response(
    response: str,
    context: Optional[str],
    question: str,
    gold: str = "",
) -> dict:
    """The A8 metrics of one response.

    Args:
        response: The generated answer.
        context: The context text injected into the prompt, after the
            prompt's budget trim. ``None`` or ``""`` when nothing was
            injected: then every content token is unsupported.
        question: The question; its own tokens are not counted.
        gold: The reference answer. Numbers that occur in it count as
            supported for number/dice precision (not for the
            supported-token rate, which measures copying from the context).

    Returns:
        ``words``, ``content_tokens``, ``supported_token_rate`` (``None``
        when the response has no content tokens), ``numbers``,
        ``number_precision`` (``None`` when it states no number),
        ``fabricated_citations`` (count), ``abstained`` and
        ``context_injected``.
    """
    context = context or ""
    q_numbers = set(numbers_and_dice(question))
    q_words = set(content_words(question))

    resp_numbers = [t for t in numbers_and_dice(response) if t not in q_numbers]
    resp_words = [t for t in content_words(response) if t not in q_words]
    tokens = resp_numbers + resp_words

    ctx_numbers = set(numbers_and_dice(context))
    ctx_words = set(content_words(context))
    gold_numbers = set(numbers_and_dice(gold))

    supported = sum(1 for t in resp_numbers if t in ctx_numbers) + sum(
        1 for t in resp_words if t in ctx_words
    )
    numbers_ok = sum(1 for t in resp_numbers if t in ctx_numbers or t in gold_numbers)

    return {
        "words": word_count(response),
        "content_tokens": len(tokens),
        "supported_token_rate": round(supported / len(tokens), 4) if tokens else None,
        "numbers": len(resp_numbers),
        "number_precision": round(numbers_ok / len(resp_numbers), 4) if resp_numbers else None,
        "fabricated_citations": len(fabricated_citations(response, context)),
        "abstained": is_abstention(response),
        "context_injected": bool(context.strip()),
    }


def outcome(passed: bool, abstained: bool, answerable: bool = True) -> str:
    """Four-way verdict of one answer.

    An abstention is judged as an abstention even when it happens to contain
    a keyword. On an answerable item, an answer that isn't a pass counts as
    ``wrong_answer``: with keyword scoring that includes incomplete answers,
    not only false ones.
    """
    if not answerable:
        return "correct_abstain" if abstained else "wrong_answer"
    if abstained:
        return "wrong_abstain"
    return "correct_answer" if passed else "wrong_answer"


# ---------------------------------------------------------------------------
# Aggregates
# ---------------------------------------------------------------------------

def _mean(values: Iterable[Optional[float]]) -> Optional[float]:
    vals = [float(v) for v in values if v is not None]
    return round(sum(vals) / len(vals), 4) if vals else None


def aggregate(scores: Sequence[dict]) -> dict:
    """Aggregate per-response scores (each with an ``outcome`` field).

    Rates are means over responses: the supported-token rate and number
    precision over the responses where they are defined, everything else
    over all responses. ``by_length`` repeats the two grounding rates per
    answer-length bucket.
    """
    n = len(scores)
    agg: dict = {
        "responses": n,
        "supported_token_rate": _mean(s["supported_token_rate"] for s in scores),
        "number_precision": _mean(s["number_precision"] for s in scores),
        "citation_rate": _mean(float(s["fabricated_citations"] > 0) for s in scores),
        "abstention_rate": _mean(float(s["abstained"]) for s in scores),
        "context_rate": _mean(float(s["context_injected"]) for s in scores),
    }
    for name in OUTCOMES:
        agg[f"{name}_rate"] = _mean(float(s["outcome"] == name) for s in scores)
    by_length: dict = {}
    for name, _ in LENGTH_BUCKETS:
        bucket = [s for s in scores if length_bucket(s["words"]) == name]
        by_length[name] = {
            "responses": len(bucket),
            "supported_token_rate": _mean(s["supported_token_rate"] for s in bucket),
            "number_precision": _mean(s["number_precision"] for s in bucket),
        }
    agg["by_length"] = by_length
    return agg
