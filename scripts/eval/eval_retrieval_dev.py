"""Offline retrieval quality on the hallucination dev set: hit@k, latency, top-1 scores.

No model is loaded. Each backend retrieves for every dev question; an answerable
item is a hit at k when its top-k passages contain the entity and every keyword
(``grimoire_ai/llm/eval/retrieval_dev.py``). The top-1 score quantiles of hits,
misses and unanswerable items are what C3c fits thresholds on.

Usage::

    # BM25 over the rules files (the default patterns), the backend C3 proposes
    python scripts/eval/eval_retrieval_dev.py

    # Against today's Jaccard backend, written to a file
    python scripts/eval/eval_retrieval_dev.py --backend fts5 --backend lexical \\
        --out evals/retrieval/open5e_dev-rules.json

    # An agent's retrieval exactly as its registry configures it (backend, corpus_include,
    # tiers with fallback_below), e.g. a tiered candidate for C3c/C3d
    python scripts/eval/eval_retrieval_dev.py --registry evals/agents/saga-fts5.json --agent saga

The indexes are cached where the agent registry caches them
(``{corpus_dir}/.cache/fts-<hash>.sqlite``, ``lexical-<hash>.pkl``), so an
agent with the same files reuses them.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))

#: The rules files: SRD, Open5e, 5etools, D&D references, encounter and dice text.
RULES_INCLUDE = ("srd_*.txt", "open5e_*.txt", "5etools_*.txt", "dnd_*.txt", "encounter_*.txt", "dice_*.txt")


def corpus_files(corpus_dir: Path, include: list[str]) -> list[Path]:
    patterns = [p.lower() for p in include]
    return [
        f for f in sorted(corpus_dir.glob("*.txt"))
        if not patterns or any(fnmatch.fnmatchcase(f.name.lower(), p) for p in patterns)
    ]


def load_backend(name: str, files: list[Path]):
    from grimoire_ai.agents.registry import AgentRegistry

    started = time.perf_counter()
    if name == "fts5":
        from grimoire_ai.corpus.fts import FtsCorpus

        corpus = FtsCorpus.from_files(files, AgentRegistry._cache_path(files, "fts", "sqlite"))
    else:
        corpus = AgentRegistry._build_corpus_cached(files, AgentRegistry._cache_path(files))
    print(f"{name}: loaded in {time.perf_counter() - started:.1f} s", flush=True)
    return corpus


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--dev", default=str(_ROOT / "evals/dev/open5e_dev.jsonl"))
    ap.add_argument("--corpus-dir", default=str(_ROOT / "data/corpus/saga"))
    ap.add_argument("--include", action="append", default=None, metavar="PATTERN",
                    help="File-name pattern to index; repeatable. Default: the rules files.")
    ap.add_argument("--backend", action="append", choices=("fts5", "lexical"), default=None,
                    help="Backend to score; repeatable. Default: fts5.")
    ap.add_argument("--registry", default="", metavar="PATH",
                    help="Score an agent's retrieval as this registry configures it, instead of "
                         "--corpus-dir/--include/--backend.")
    ap.add_argument("--agent", default="saga", help="Agent key in --registry (default: saga).")
    ap.add_argument("--out", default="", help="Write the full results (with per-item records) as JSON.")
    args = ap.parse_args(argv)
    if args.registry:
        return _score_agent(args)

    from grimoire_ai.llm.eval.retrieval_dev import KS, evaluate

    include = args.include or list(RULES_INCLUDE)
    files = corpus_files(Path(args.corpus_dir), include)
    if not files:
        print(f"No .txt file in {args.corpus_dir} matches {include}.")
        return 1
    size = sum(f.stat().st_size for f in files)
    print(f"{len(files)} files, {size / 2**20:.1f} MiB, patterns {include}")
    items = [json.loads(line) for line in Path(args.dev).read_text(encoding="utf-8").splitlines() if line.strip()]

    out = {"dev": Path(args.dev).name, "corpus_dir": args.corpus_dir, "include": include,
           "files": len(files), "bytes": size, "backends": {}}
    for name in args.backend or ["fts5"]:
        corpus = load_backend(name, files)
        res = evaluate(lambda q, k: corpus.query(q, top_k=k), items)
        out["backends"][name] = res
        hits = "  ".join(f"hit@{k} {res['hit_at'][str(k)]:.1%}" for k in KS)
        print(f"\n{name:<8} {hits}   {res['ms_per_query']} ms/query   no result: {res['no_result']}")
        for tpl, t in res["by_template"].items():
            print(f"    {tpl:<28} n={t['n']:<3} " + "  ".join(f"hit@{k} {t[f'hit@{k}']:.0%}" for k in KS))
        print("    top-1 score quantiles (p10 / p25 / p50 / p75 / p90):")
        for group, q in res["top1_scores"].items():
            vals = " / ".join(str(q[k]) for k in ("p10", "p25", "p50", "p75", "p90")) if q.get("n") else "-"
            print(f"      {group:<13} n={q.get('n', 0):<4} {vals}")

    if args.out:
        p = Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"\nWrote {p}")
    return 0


def _score_agent(args) -> int:
    """Score one agent's retrieval as its registry builds it (backend, filter, tiers)."""
    from grimoire_ai.agents.registry import AgentRegistry
    from grimoire_ai.llm.eval.retrieval_dev import KS, evaluate

    reg = AgentRegistry(args.registry)
    cfg = reg.get(args.agent)
    files = reg.corpus_files(args.agent)
    if not files:
        print(f"Agent {args.agent!r} in {args.registry} has no corpus files.")
        return 1
    tiers = [(t.name, t.fallback_below) for t in cfg.retrieval_tiers]
    print(f"{len(files)} files, {sum(f.stat().st_size for f in files) / 2**20:.1f} MiB, "
          f"backend {cfg.retrieval_backend}, tiers {tiers or 'none'}")
    started = time.perf_counter()
    corpus = reg._agent_corpus(cfg)
    print(f"loaded in {time.perf_counter() - started:.1f} s", flush=True)
    items = [json.loads(line) for line in Path(args.dev).read_text(encoding="utf-8").splitlines() if line.strip()]
    res = evaluate(lambda q, k: corpus.query(q, top_k=k), items)
    name = f"agent:{args.agent}"
    hits = "  ".join(f"hit@{k} {res['hit_at'][str(k)]:.1%}" for k in KS)
    print(f"\n{name}  {hits}   {res['ms_per_query']} ms/query   no result: {res['no_result']}")
    print("    top-1 score quantiles (p10 / p25 / p50 / p75 / p90):")
    for group, q in res["top1_scores"].items():
        vals = " / ".join(str(q[k]) for k in ("p10", "p25", "p50", "p75", "p90")) if q.get("n") else "-"
        print(f"      {group:<13} n={q.get('n', 0):<4} {vals}")
    if args.out:
        out = {"dev": Path(args.dev).name, "registry": args.registry, "agent": args.agent,
               "backend": cfg.retrieval_backend, "tiers": tiers, "files": len(files), "backends": {name: res}}
        p = Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"\nWrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
