"""Offline retrieval quality on the hallucination dev set (roadmap C3a).

No model is involved: a retriever is scored on whether its top-k passages,
joined as the prompt joins them, contain what the dev item's answer needs.
That separates the retriever from the reader, which the A8c diagnostic showed
both fail (``docs/retrieval_fts5.md`` §2).

- **hit@k** (answerable items): the top-k passages contain the item's entity
  name and every keyword, case-insensitively.
- **Top-1 scores** of hits, misses and unanswerable items, as quantiles: what
  C3c fits CRAG's thresholds and the tiers' ``fallback_below`` on. Only on the
  dev set, never on the quiz (roadmap ground rule 3).
"""

from __future__ import annotations

import time
from typing import Callable, Sequence

import numpy as np

from grimoire_ai.corpus.corpus import QueryResult

KS = (1, 3, 5)
QUANTILES = (0.1, 0.25, 0.5, 0.75, 0.9)

Retriever = Callable[[str, int], list[QueryResult]]


def passage_hit(passages: Sequence[str], item: dict) -> bool:
    """Whether *passages* together contain the item's entity and all its keywords."""
    joined = "\n".join(passages).lower()
    return item["entity"].lower() in joined and all(k.lower() in joined for k in item["keywords"])


def _quantiles(values: list[float]) -> dict:
    if not values:
        return {"n": 0}
    q = np.quantile(np.asarray(values, dtype=float), QUANTILES)
    return {"n": len(values), **{f"p{int(p * 100)}": round(float(v), 4) for p, v in zip(QUANTILES, q)}}


def evaluate(retrieve: Retriever, items: Sequence[dict], ks: Sequence[int] = KS) -> dict:
    """Score *retrieve* on the dev *items*.

    Returns hit@k overall and per template, per-query latency, the top-1
    score quantiles of hits, misses (hit@1 false) and unanswerable items, and
    per-item records.
    """
    top = max(ks)
    records = []
    started = time.perf_counter()
    for it in items:
        results = retrieve(it["user"], top)
        texts = [r.excerpt or "" for r in results]
        rec = {
            "user": it["user"],
            "template": it.get("template", ""),
            "answerable": bool(it.get("answerable", True)),
            "top_score": float(results[0].score) if results else None,
            "sources": [r.source for r in results],
        }
        if rec["answerable"]:
            rec["hits"] = {str(k): passage_hit(texts[:k], it) for k in ks}
        records.append(rec)
    elapsed = time.perf_counter() - started

    answerable = [r for r in records if r["answerable"]]
    hit_at = {
        str(k): round(sum(r["hits"][str(k)] for r in answerable) / len(answerable), 4) if answerable else None
        for k in ks
    }
    by_template: dict[str, dict] = {}
    for tpl in sorted({r["template"] for r in answerable}):
        rs = [r for r in answerable if r["template"] == tpl]
        by_template[tpl] = {
            "n": len(rs), **{f"hit@{k}": round(sum(r["hits"][str(k)] for r in rs) / len(rs), 4) for k in ks},
        }

    def scores(rs: list[dict]) -> list[float]:
        return [r["top_score"] for r in rs if r["top_score"] is not None]

    return {
        "items": len(records),
        "answerable": len(answerable),
        "hit_at": hit_at,
        "by_template": by_template,
        "ms_per_query": round(elapsed / max(len(records), 1) * 1000, 2),
        "top1_scores": {
            "hit": _quantiles(scores([r for r in answerable if r["hits"]["1"]])) if 1 in ks else {},
            "miss": _quantiles(scores([r for r in answerable if not r["hits"]["1"]])) if 1 in ks else {},
            "unanswerable": _quantiles(scores([r for r in records if not r["answerable"]])),
        },
        "no_result": sum(r["top_score"] is None for r in records),
        "records": records,
    }
