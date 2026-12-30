"""Pinned eval suite, baseline files and paired comparison (roadmap A1).

Design: ``docs/eval_baseline.md``. A *baseline* is one JSON file per
checkpoint that records how it was measured (suite version, seeds, decoding
settings, corpus, code) and every per-item result. ``compare`` lines two
baselines up item by item and gives, per metric, the paired difference, a 95%
interval and a verdict, plus the ship rule of ground rule 1: a win on a
primary metric (Holm-corrected) and no regression (unadjusted).

The suite measures the *agent* as ``agents.json`` builds it -- corpus, CRAG,
generation config -- with the checkpoint swapped in, so quiz answers are
grounded as they are in chat.

Statistics are plain NumPy: a paired bootstrap over items for every metric,
and an exact McNemar test for pass/fail and hit/miss metrics.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import platform
import subprocess
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Optional, Sequence

import numpy as np

if TYPE_CHECKING:
    from grimoire_ai.agents.registry import AgentConfig, AgentRegistry
    from grimoire_ai.llm.inference.engine import InferenceEngine
    from grimoire_ai.llm.inference.sampler import GenerationConfig

SCHEMA_VERSION = 1
# 2: grounding metrics and the injected context per quiz item (roadmap A8).
SUITE_VERSION = 2
DEFAULT_SEEDS: tuple[int, ...] = tuple(range(10))
GREEDY_MAX_NEW_TOKENS = 128
PASS_THRESHOLD = 0.5
BOOTSTRAP_RESAMPLES = 10_000
ALPHA = 0.05

# Metrics that decide the ship rule. The held-out loss joins them only when
# both baselines measured it on documents their checkpoints never saw.
PRIMARY_METRICS = (
    "quiz_sampled.pass_rate",
    "quiz_sampled.token_f1",
    "quiz_greedy.pass_rate",
    "retrieval.hit_rate",
)


# ---------------------------------------------------------------------------
# Identity and provenance helpers
# ---------------------------------------------------------------------------

def item_key(text: str) -> str:
    """Stable 12-hex-digit key for a quiz question or retrieval query."""
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()[:12]


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk_size):
            h.update(block)
    return h.hexdigest()


def sha256_json(obj) -> str:
    """SHA-256 of *obj* as canonical JSON (sorted keys, no whitespace)."""
    text = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def repo_relative(path: str | Path, root: str | Path) -> str:
    """*path* relative to *root* in POSIX form when it lies inside it, else as given.

    Baseline files are committed, so they never record a machine's absolute paths.
    """
    p, r = Path(path).resolve(), Path(root).resolve()
    return p.relative_to(r).as_posix() if p.is_relative_to(r) else Path(path).as_posix()


def corpus_manifest(files: Sequence[Path], root: Path) -> dict:
    """File count and the SHA-256 of the sorted (relative path, content hash) list."""
    entries = sorted(f"{repo_relative(f, root)}\t{sha256_file(f)}" for f in files)
    return {
        "files": len(entries),
        "manifest_sha256": hashlib.sha256("\n".join(entries).encode("utf-8")).hexdigest(),
    }


def git_state(root: Path) -> dict:
    """Current commit and whether tracked files differ from it."""
    def _git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=root, capture_output=True, text=True, check=True,
        ).stdout.strip()

    try:
        commit = _git("rev-parse", "HEAD")
        dirty = bool(_git("status", "--porcelain", "--untracked-files=no"))
    except (OSError, subprocess.CalledProcessError):
        return {"git_commit": None, "dirty": None}
    return {"git_commit": commit, "dirty": dirty}


# ---------------------------------------------------------------------------
# Decoding settings
# ---------------------------------------------------------------------------

def sampled_config(agent_gen_config: dict) -> "GenerationConfig":
    """The agent's generation config, exactly as chat uses it."""
    from grimoire_ai.llm.inference.sampler import GenerationConfig

    return GenerationConfig(**agent_gen_config)


def greedy_config(agent_gen_config: dict) -> "GenerationConfig":
    """The agent's generation config made greedy and capped at 128 tokens.

    Repetition penalty and loop guard stay as the agent has them: only the
    sampling is taken out, so the greedy run is deterministic.
    """
    from grimoire_ai.llm.inference.sampler import GenerationConfig

    cfg = dict(agent_gen_config)
    cfg.update(
        max_new_tokens=GREEDY_MAX_NEW_TOKENS,
        temperature=0.0,
        top_k=1,
        top_p=1.0,
        adaptive_temperature=False,
    )
    return GenerationConfig(**cfg)


# ---------------------------------------------------------------------------
# Running the suite
# ---------------------------------------------------------------------------

# Per-response grounding fields stored on each quiz item (roadmap A8).
GROUNDING_FIELDS = (
    "words", "supported_token_rate", "number_precision", "fabricated_citations",
    "abstained", "context_injected", "outcome",
)


def _grounding(ex: dict, r: dict) -> dict:
    """A8 scores of one quiz response, plus its four-way outcome."""
    from grimoire_ai.llm.eval import grounding

    g = grounding.score_response(
        r["response"], r.get("context"), ex["user"], ex.get("assistant", ""),
    )
    g["outcome"] = grounding.outcome(
        bool(r["pass"]), g["abstained"], bool(ex.get("answerable", True)),
    )
    return g


def _quiz_items(examples: list[dict], results: list[dict]) -> list[dict]:
    items = []
    for ex, r in zip(examples, results):
        g = _grounding(ex, r)
        # On an unanswerable item the right answer is an abstention, so that
        # is what passing means there; keyword recall has nothing to find.
        passed = bool(r["pass"]) if ex.get("answerable", True) else g["abstained"]
        items.append({
            "id": item_key(ex["user"]),
            "pass": passed,
            "keyword_recall": r["keyword_recall"],
            "token_f1": r["token_f1"],
            "response": r["response"],
            "context": r.get("context"),
            **{k: g[k] for k in GROUNDING_FIELDS},
        })
    return items


def _mean(values: Sequence[Optional[float]]) -> Optional[float]:
    vals = [v for v in values if v is not None]
    return round(float(np.mean(vals)), 4) if vals else None


def run_suite(
    engine: "InferenceEngine",
    quiz_examples: list[dict],
    queries: list[dict],
    agent_gen_config: dict,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    on_progress: Optional[Callable[[str], None]] = None,
    context_mode: str = "retrieved",
) -> dict:
    """Run every suite run on *engine* and return the ``runs`` section.

    ``heldout_loss`` is ``None`` until the held-out documents exist (A1b).
    *context_mode* applies to both quiz runs (see ``eval_quiz``); the
    retrieval run always retrieves.
    """
    from grimoire_ai.llm.eval import grounding
    from grimoire_ai.llm.eval.quiz import eval_quiz
    from grimoire_ai.llm.eval.retrieval import eval_retrieval

    def _log(msg: str) -> None:
        if on_progress:
            on_progress(msg)

    _log("── quiz, greedy ──")
    greedy = eval_quiz(
        engine=engine, examples=quiz_examples, gen_config=greedy_config(agent_gen_config),
        pass_threshold=PASS_THRESHOLD, on_progress=on_progress, seed=None,
        context_mode=context_mode,
    )
    greedy_items = _quiz_items(quiz_examples, greedy["results"])

    per_seed: list[list[dict]] = []
    for s in seeds:
        _log(f"── quiz, sampled, seed {s} ──")
        res = eval_quiz(
            engine=engine, examples=quiz_examples, gen_config=sampled_config(agent_gen_config),
            pass_threshold=PASS_THRESHOLD, on_progress=on_progress, seed=s,
            context_mode=context_mode,
        )
        per_seed.append(_quiz_items(quiz_examples, res["results"]))

    sampled_items = []
    for i, ex in enumerate(quiz_examples):
        runs = [seed_items[i] for seed_items in per_seed]
        sampled_items.append({
            "id": item_key(ex["user"]),
            "pass": [r["pass"] for r in runs],
            "keyword_recall": [r["keyword_recall"] for r in runs],
            "token_f1": [r["token_f1"] for r in runs],
            "responses": [r["response"] for r in runs],
            # Retrieval doesn't depend on the seed, so the context is stored once.
            "context": runs[0]["context"] if runs else None,
            **{k: [r[k] for r in runs] for k in GROUNDING_FIELDS},
        })
    seed_pass_rates = [float(np.mean([it["pass"] for it in items])) for items in per_seed]

    retrieval_run = None
    if getattr(engine, "corpus", None) is not None:
        _log("── retrieval ──")
        retrieval = eval_retrieval(engine=engine, queries=queries, on_progress=on_progress)
        retrieval_items = [
            {"id": item_key(q["query"]), "hit": bool(r["hit"]), "top_score": r["top_score"]}
            for q, r in zip(queries, retrieval["per_query"])
        ]
        retrieval_run = {
            "aggregate": {"hit_rate": _mean([float(it["hit"]) for it in retrieval_items])},
            "items": retrieval_items,
        }
    else:
        _log("── retrieval: not measured, the agent has no corpus ──")

    return {
        "quiz_greedy": {
            "aggregate": {
                "pass_rate": _mean([float(it["pass"]) for it in greedy_items]),
                "keyword_recall": _mean([it["keyword_recall"] for it in greedy_items]),
                "token_f1": _mean([it["token_f1"] for it in greedy_items]),
                "grounding": grounding.aggregate(greedy_items),
            },
            "items": greedy_items,
        },
        "quiz_sampled": {
            "aggregate": {
                "pass_rate": _mean([_mean([float(p) for p in it["pass"]]) for it in sampled_items]),
                "keyword_recall": _mean([_mean(it["keyword_recall"]) for it in sampled_items]),
                "token_f1": _mean([_mean(it["token_f1"]) for it in sampled_items]),
                "pass_rate_per_seed": [round(r, 4) for r in seed_pass_rates],
                "pass_rate_seed_sd": (
                    round(float(np.std(seed_pass_rates, ddof=1)), 4) if len(seeds) > 1 else None
                ),
                # Pooled over every (item, seed) response.
                "grounding": grounding.aggregate(
                    [it for seed_items in per_seed for it in seed_items]
                ),
            },
            "items": sampled_items,
        },
        # None when the agent has no corpus: nothing to measure, not a 0% hit rate.
        "retrieval": retrieval_run,
        "heldout_loss": None,
    }


def build_baseline(
    *,
    name: str,
    runs: dict,
    registry: "AgentRegistry",
    agent_key: str,
    checkpoint_path: str | Path,
    quiz_path: str | Path,
    queries: list[dict],
    seeds: Sequence[int],
    repo_root: str | Path,
    device: str,
    created: Optional[str] = None,
    context_mode: str = "retrieved",
) -> dict:
    """The complete baseline document for *runs*."""
    import torch

    import grimoire_ai

    root = Path(repo_root)
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = registry.get(agent_key)
    registry_path = Path(getattr(registry, "_path", root / "agents.json"))
    return {
        "schema_version": SCHEMA_VERSION,
        "name": name,
        "created": created or date.today().isoformat(),
        "suite": {
            "version": SUITE_VERSION,
            "quiz": {
                "path": repo_relative(quiz_path, root),
                "sha256": sha256_file(quiz_path),
                "items": len(runs["quiz_greedy"]["items"]),
            },
            "queries_sha256": sha256_json(queries),
            "heldout_list_sha256": None,
            "seeds": list(seeds),
            "greedy_max_new_tokens": GREEDY_MAX_NEW_TOKENS,
            "pass_threshold": PASS_THRESHOLD,
            "context_mode": context_mode,
        },
        "checkpoint": {
            "path": repo_relative(checkpoint_path, root),
            "sha256": sha256_file(checkpoint_path),
            "step": ckpt.get("step"),
            "config": ckpt.get("config"),
            "provenance": ckpt.get("provenance"),
        },
        "agent": {
            "key": agent_key,
            "agents_json_sha256": sha256_file(registry_path) if registry_path.is_file() else None,
            **agent_fields(cfg),
        },
        "corpus": {
            "dirs": list(cfg.corpus_dirs),
            "include": list(cfg.corpus_include),
            "backend": cfg.retrieval_backend,
            **corpus_manifest(registry.corpus_files(agent_key), root),
        },
        "code": {**git_state(root), "grimoire_version": grimoire_ai.__version__},
        "environment": {
            "device": device,
            "torch": torch.__version__,
            "python": platform.python_version(),
        },
        "runs": runs,
    }


def write_baseline(path: str | Path, baseline: dict) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(baseline, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def load_baseline(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def agent_fields(cfg: "AgentConfig") -> dict:
    """The agent settings a baseline records: everything but the checkpoint and the labels.

    Retrieval tiers are recorded as plain JSON objects (``include`` as a list),
    so a recorded agent compares equal to the same agent loaded again.
    """
    fields = {
        f.name: getattr(cfg, f.name) for f in dataclasses.fields(cfg)
        if f.name not in ("checkpoint", "display_name", "description")
    }
    if "retrieval_tiers" in fields:
        fields["retrieval_tiers"] = [
            {"name": t.name, "include": list(t.include), "fallback_below": t.fallback_below}
            for t in fields["retrieval_tiers"]
        ]
    return fields


def default_reference(
    paths: Sequence[str | Path], candidate: dict, current_agent: dict,
) -> list[Path]:
    """The baselines among *paths* that can be the candidate's default reference.

    Production's checkpoint can have several baselines: other context modes,
    other quizzes, and agent settings production no longer uses (such as
    retrieval before it was switched off). Kept are those measured on the
    candidate's quiz, in its context mode, with the agent settings of
    *current_agent* (the agent as ``agents.json`` configures it now, from
    ``agent_fields``). More than one left means an A/A re-run; the caller
    then has to name the reference.
    """
    from grimoire_ai.agents.registry import AgentConfig

    # A setting added after a baseline was written had its default then.
    defaults = {
        f.name: f.default if f.default is not dataclasses.MISSING else f.default_factory()
        for f in dataclasses.fields(AgentConfig)
        if f.default is not dataclasses.MISSING or f.default_factory is not dataclasses.MISSING
    }
    want_quiz = candidate.get("suite", {}).get("quiz", {}).get("sha256")
    want_mode = baseline_context_mode(candidate)
    current = json.loads(json.dumps(current_agent))  # tuples and the like as JSON gives them back
    kept = []
    for p in paths:
        b = load_baseline(p)
        recorded = b.get("agent", {})
        agent = {k: recorded.get(k, defaults.get(k)) for k in current}
        if (
            b.get("suite", {}).get("quiz", {}).get("sha256") == want_quiz
            and baseline_context_mode(b) == want_mode
            and agent == current
        ):
            kept.append(Path(p))
    return kept


def find_baselines_for_checkpoint(
    directory: str | Path, checkpoint_sha256: str, exclude: Sequence[str | Path] = (),
) -> list[Path]:
    """Baselines in *directory* measured on the checkpoint with this hash.

    Paths in *exclude* (e.g. the candidate itself) are skipped. More than one
    match happens when a checkpoint has several runs, such as production and
    its A/A re-run; the caller then has to name the reference.
    """
    skip = {Path(e).resolve() for e in exclude}
    found = []
    for p in sorted(Path(directory).glob("*.json")):
        if p.resolve() in skip:
            continue
        try:
            if load_baseline(p)["checkpoint"]["sha256"] == checkpoint_sha256:
                found.append(p)
        except (KeyError, TypeError, ValueError):
            continue
    return found


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value for *b* and *c* discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2.0 ** n
    return min(1.0, 2.0 * tail)


def paired_bootstrap(
    diffs: Sequence[float],
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = 0,
    alpha: float = ALPHA,
    weights: Optional[Sequence[float]] = None,
) -> tuple[float, float, float, float]:
    """Mean of *diffs*, its percentile interval and a bootstrap p-value.

    Items are resampled with replacement. With *weights* the statistic is
    the weighted mean (e.g. per-document losses weighted by token count).
    The p-value is twice the smaller share of resampled means on either
    side of zero, capped at 1.

    Returns:
        ``(mean, low, high, p_value)``.
    """
    d = np.asarray(diffs, dtype=float)
    w = np.ones_like(d) if weights is None else np.asarray(weights, dtype=float)
    if d.size == 0:
        return (float("nan"),) * 3 + (1.0,)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, size=(resamples, d.size))
    boot = (d[idx] * w[idx]).sum(axis=1) / w[idx].sum(axis=1)
    mean = float((d * w).sum() / w.sum())
    low, high = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    p = min(1.0, 2.0 * min(float(np.mean(boot <= 0)), float(np.mean(boot >= 0))))
    return mean, float(low), float(high), p


def holm(p_values: Sequence[float], alpha: float = ALPHA) -> list[bool]:
    """Which hypotheses Holm's step-down procedure rejects at family-wise *alpha*."""
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    rejected = [False] * len(p_values)
    m = len(p_values)
    for rank, i in enumerate(order):
        if p_values[i] <= alpha / (m - rank):
            rejected[i] = True
        else:
            break
    return rejected


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------

@dataclass
class MetricComparison:
    metric: str
    reference: Optional[float]
    candidate: Optional[float]
    diff: float
    low: float
    high: float
    p_value: float
    verdict: str                 # "better" | "worse" | "no difference"
    primary: bool
    n_items: int
    higher_is_better: bool = True
    holm_rejected: bool = False
    note: str = ""
    extra: dict = field(default_factory=dict)


@dataclass
class Comparison:
    candidate: str
    reference: str
    metrics: list[MetricComparison]
    win: bool
    regression: bool
    # (candidate, reference). Different modes are the oracle diagnostic (A8b):
    # a comparison of contexts, not a ship decision.
    context_modes: tuple[str, str] = ("retrieved", "retrieved")
    notes: list[str] = field(default_factory=list)

    @property
    def same_context(self) -> bool:
        return self.context_modes[0] == self.context_modes[1]

    @property
    def ship(self) -> bool:
        return self.win and not self.regression and self.same_context

    def to_markdown(self) -> str:
        lines = [
            f"Candidate `{self.candidate}` against `{self.reference}` (paired, 95% intervals).",
            "",
        ]
        if not self.same_context:
            lines += [
                f"Context modes differ: candidate `{self.context_modes[0]}`, reference "
                f"`{self.context_modes[1]}`. This compares contexts, not checkpoints; "
                f"no ship decision.",
                "",
            ]
        lines += [
            "| Metric | Reference | Candidate | Δ (95% CI) | p | Verdict |",
            "|---|---|---|---|---|---|",
        ]
        for m in self.metrics:
            name = f"**{m.metric}**" if m.primary else m.metric
            verdict = m.verdict + (" (Holm)" if m.holm_rejected else "")
            if m.note:
                verdict += f"; {m.note}"
            lines.append(
                f"| {name} | {_fmt(m.reference)} | {_fmt(m.candidate)} | "
                f"{m.diff:+.4f} ({m.low:+.4f}, {m.high:+.4f}) | {m.p_value:.3f} | {verdict} |"
            )
        lines += [""] + [f"Note: {n}" for n in self.notes] + ([""] if self.notes else [])
        lines += [
            f"Primary metrics in bold. Win: {'yes' if self.win else 'no'}. "
            f"Regression: {'yes' if self.regression else 'no'}. "
            f"**{'Ship' if self.ship else 'Do not ship'}.**",
        ]
        return "\n".join(lines)


def _fmt(v: Optional[float]) -> str:
    return "–" if v is None else f"{v:.4f}"


def _check_comparable(cand: dict, ref: dict) -> None:
    def _same(path: str) -> bool:
        a, b = cand, ref
        for part in path.split("."):
            a, b = a.get(part) if a else None, b.get(part) if b else None
        return a == b

    # Seeds may differ: sampled items are compared through their per-item
    # means, and the A/A check (production with other seeds) relies on it.
    for path in ("schema_version", "suite.version", "suite.quiz.sha256",
                 "suite.queries_sha256", "suite.heldout_list_sha256"):
        if not _same(path):
            raise ValueError(
                f"Baselines are not comparable: '{path}' differs. Re-run the older one "
                f"with the current suite."
            )


def _aligned(cand_items: list[dict], ref_items: list[dict], run: str) -> list[tuple[dict, dict]]:
    c = {it["id"]: it for it in cand_items}
    r = {it["id"]: it for it in ref_items}
    if set(c) != set(r):
        raise ValueError(f"Baselines are not comparable: the items of '{run}' differ.")
    return [(c[k], r[k]) for k in sorted(r)]


def _item_value(
    item: dict, key: str, value: Optional[Callable[[object], float]] = None,
) -> Optional[float]:
    """The item's value for *key*: the mean over seeds for a sampled item.

    *value* maps one raw per-response value to a number first (e.g. an
    outcome label to 1.0 when it is ``wrong_answer``); ``None`` values are
    skipped.
    """
    v = item[key]
    conv = value or float
    if isinstance(v, list):
        vals = [conv(x) for x in v if x is not None]
        return float(np.mean(vals)) if vals else None
    return None if v is None else conv(v)


def _metric(
    name: str,
    pairs: list[tuple[dict, dict]],
    key: str,
    *,
    primary: bool,
    binary: bool,
    resamples: int,
    seed: int,
    alpha: float,
    higher_is_better: bool = True,
    value: Optional[Callable[[object], float]] = None,
) -> MetricComparison:
    values = [(_item_value(c, key, value), _item_value(r, key, value)) for c, r in pairs]
    values = [(cv, rv) for cv, rv in values if cv is not None and rv is not None]
    diffs = [cv - rv for cv, rv in values]
    mean, low, high, p = paired_bootstrap(diffs, resamples=resamples, seed=seed, alpha=alpha)
    extra: dict = {}
    if binary:
        b = sum(1 for cv, rv in values if cv > rv)   # candidate right, reference wrong
        c = sum(1 for cv, rv in values if cv < rv)
        p = mcnemar_exact(b, c)
        extra = {"candidate_only": b, "reference_only": c}
    ref_mean = float(np.mean([rv for _, rv in values])) if values else None
    cand_mean = float(np.mean([cv for cv, _ in values])) if values else None
    return MetricComparison(
        metric=name, reference=ref_mean, candidate=cand_mean, diff=mean, low=low, high=high,
        p_value=p, verdict=_verdict(low, high, higher_is_better=higher_is_better),
        primary=primary, n_items=len(values), higher_is_better=higher_is_better, extra=extra,
    )


# Grounding metrics (roadmap A8): (name, item field, higher is better, value map).
# Not primary: they inform a ship decision but don't gate it until A2's noise
# band and the oracle diagnostic have shown how they behave.
_GROUNDING_METRICS: tuple[tuple[str, str, bool, Optional[Callable[[object], float]]], ...] = (
    ("wrong_answer_rate", "outcome", False, lambda o: float(o == "wrong_answer")),
    ("supported_token_rate", "supported_token_rate", True, None),
    ("number_precision", "number_precision", True, None),
    ("citation_rate", "fabricated_citations", False, lambda c: float(c > 0)),
)


def _grounding_metrics(
    run: str, pairs: list[tuple[dict, dict]], *, resamples: int, seed: int, alpha: float,
) -> list[MetricComparison]:
    """A8 rows for one quiz run; none when either baseline predates suite 2."""
    if not pairs or any("outcome" not in it for pair in pairs for it in pair):
        return []
    return [
        _metric(
            f"{run}.{name}", pairs, key, primary=False, binary=False,
            resamples=resamples, seed=seed, alpha=alpha,
            higher_is_better=higher, value=value,
        )
        for name, key, higher, value in _GROUNDING_METRICS
    ]


def _verdict(low: float, high: float, higher_is_better: bool) -> str:
    if low > 0:
        return "better" if higher_is_better else "worse"
    if high < 0:
        return "worse" if higher_is_better else "better"
    return "no difference"


def compare(
    candidate: dict,
    reference: dict,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = 0,
    alpha: float = ALPHA,
) -> Comparison:
    """Paired comparison of two baselines measured with the same suite."""
    _check_comparable(candidate, reference)
    cr, rr = candidate["runs"], reference["runs"]
    kw = dict(resamples=resamples, seed=seed, alpha=alpha)
    metrics: list[MetricComparison] = []

    greedy = _aligned(cr["quiz_greedy"]["items"], rr["quiz_greedy"]["items"], "quiz_greedy")
    sampled = _aligned(cr["quiz_sampled"]["items"], rr["quiz_sampled"]["items"], "quiz_sampled")

    metrics.append(_metric("quiz_sampled.pass_rate", sampled, "pass", primary=True, binary=False, **kw))
    metrics.append(_metric("quiz_sampled.token_f1", sampled, "token_f1", primary=True, binary=False, **kw))
    metrics.append(_metric("quiz_sampled.keyword_recall", sampled, "keyword_recall", primary=False, binary=False, **kw))
    metrics.append(_metric("quiz_greedy.pass_rate", greedy, "pass", primary=True, binary=True, **kw))
    metrics.append(_metric("quiz_greedy.token_f1", greedy, "token_f1", primary=False, binary=False, **kw))
    metrics.append(_metric("quiz_greedy.keyword_recall", greedy, "keyword_recall", primary=False, binary=False, **kw))
    notes: list[str] = []
    if cr.get("retrieval") and rr.get("retrieval"):
        retrieval = _aligned(cr["retrieval"]["items"], rr["retrieval"]["items"], "retrieval")
        ret = _metric("retrieval.hit_rate", retrieval, "hit", primary=True, binary=True, **kw)
        same_retrieval = (
            candidate.get("corpus") == reference.get("corpus")
            and all(
                candidate.get("agent", {}).get(k) == reference.get("agent", {}).get(k)
                for k in ("corpus_dirs", "corpus_include", "retrieval_backend", "retrieval_tiers", "crag",
                          "crag_lower_threshold", "crag_upper_threshold")
            )
        )
        if same_retrieval:
            ret.note = "unchanged by construction (same corpus and retrieval settings)"
        metrics.append(ret)
    else:
        missing = [n for n, r in (("candidate", cr), ("reference", rr)) if not r.get("retrieval")]
        notes.append(
            f"retrieval.hit_rate not compared: the {' and the '.join(missing)} agent has no "
            f"corpus. The quiz metrics decide."
        )

    for run, pairs in (("quiz_sampled", sampled), ("quiz_greedy", greedy)):
        metrics.extend(_grounding_metrics(run, pairs, **kw))

    ch, rh = cr.get("heldout_loss"), rr.get("heldout_loss")
    if ch and rh:
        metrics.append(_heldout_metric(ch, rh, **kw))

    primaries = [m for m in metrics if m.primary]
    for m, rejected in zip(primaries, holm([m.p_value for m in primaries], alpha=alpha)):
        m.holm_rejected = rejected
    win = any(m.holm_rejected and m.verdict == "better" for m in primaries)
    regression = any(m.verdict == "worse" for m in primaries)
    return Comparison(
        candidate=candidate.get("name", "candidate"),
        reference=reference.get("name", "reference"),
        metrics=metrics, win=win, regression=regression,
        context_modes=(baseline_context_mode(candidate), baseline_context_mode(reference)),
        notes=notes,
    )


def baseline_context_mode(baseline: dict) -> str:
    """The quiz runs' context mode; ``retrieved`` for files that predate A8b."""
    return baseline.get("suite", {}).get("context_mode") or "retrieved"


def _heldout_metric(cand: dict, ref: dict, *, resamples: int, seed: int, alpha: float) -> MetricComparison:
    """Token-weighted per-document loss difference; lower is better."""
    c_docs = {d["id"]: d for d in cand["documents"]}
    r_docs = {d["id"]: d for d in ref["documents"]}
    if set(c_docs) != set(r_docs):
        raise ValueError("Baselines are not comparable: the held-out documents differ.")
    keys = sorted(r_docs)
    diffs = [c_docs[k]["loss"] - r_docs[k]["loss"] for k in keys]
    weights = [r_docs[k]["tokens"] for k in keys]
    mean, low, high, p = paired_bootstrap(diffs, resamples=resamples, seed=seed, alpha=alpha, weights=weights)
    gate = cand.get("contamination") == "held_out" and ref.get("contamination") == "held_out"
    return MetricComparison(
        metric="heldout_loss", reference=ref.get("loss"), candidate=cand.get("loss"),
        diff=mean, low=low, high=high, p_value=p,
        verdict=_verdict(low, high, higher_is_better=False), primary=gate,
        n_items=len(keys), higher_is_better=False,
        note="" if gate else "not a gate metric: at least one checkpoint trained on these documents",
    )
