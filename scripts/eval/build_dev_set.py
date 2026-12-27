"""Build the hallucination dev set (roadmap A8b): evals/dev/open5e_dev.jsonl.

Design: docs/hallucination_metrics.md §6. Questions about fields of the
Open5e SRD passages that the fine-tune's templates never asked about, each
with its gold context, plus about 15% unanswerable questions about invented
monsters and spells. Use it to fit and tune (C7, C9, C10 thresholds, the
decoding ablation) and for the oracle diagnostic; the quiz stays a test set.

Checks before writing:

- no question also occurs in any data/finetune/*.jsonl file or the quiz;
- no invented name occurs anywhere in the agent's corpus (case-insensitive);
- every keyword occurs in its item's gold context.

Usage
-----
    python scripts/eval/build_dev_set.py
    python scripts/eval/build_dev_set.py --seed 1 --output evals/dev/open5e_dev_seed1.jsonl

The output is committed. Re-running with the same inputs and seed writes the
same file; its SHA-256 is printed for the baseline record.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _seen_questions(finetune_dir: Path, quiz: Path) -> list[str]:
    seen: list[str] = []
    for path in sorted(finetune_dir.glob("*.jsonl")) + [quiz]:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    user = json.loads(line).get("user")
                except json.JSONDecodeError:
                    continue
                if isinstance(user, str):
                    seen.append(user)
    return seen


def _unseen_in_corpus(corpus_dirs: list[Path]):
    """A filter that drops names occurring in any corpus file (one pass per call)."""
    def keep(names: list[str]) -> list[str]:
        if not names:
            return names
        pattern = re.compile("|".join(re.escape(n.lower()) for n in names))
        found: set[str] = set()
        for d in corpus_dirs:
            for path in sorted(d.rglob("*.txt")):
                text = path.read_text(encoding="utf-8", errors="replace").lower()
                found.update(m.group(0) for m in pattern.finditer(text))
        print(f"  {len(found)} of {len(names)} invented names occur in the corpus; dropped")
        return [n for n in names if n.lower() not in found]
    return keep


def main(argv: list[str] | None = None) -> int:
    from grimoire_ai.llm.eval import devset
    from grimoire_ai.llm.eval.baseline import sha256_file

    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--qa", default=str(ROOT / "data/finetune/open5e_qa.jsonl"), metavar="JSONL",
                   help="Source of the passages (their 'context' field).")
    p.add_argument("--finetune-dir", default=str(ROOT / "data/finetune"), metavar="DIR",
                   help="Every *.jsonl here counts as seen fine-tune data.")
    p.add_argument("--quiz", default=str(ROOT / "scripts/eval/data/saga_quiz.jsonl"), metavar="JSONL")
    p.add_argument("--corpus-dir", action="append", default=None, metavar="DIR",
                   help="Corpus directory to check invented names against (repeatable; "
                        "default data/corpus/saga).")
    p.add_argument("--seed", type=int, default=devset.DEFAULT_SEED)
    p.add_argument("--output", default=str(ROOT / "evals/dev/open5e_dev.jsonl"), metavar="JSONL")
    args = p.parse_args(argv)

    qa = Path(args.qa)
    if not qa.is_file():
        print(f"{qa} not found. Regenerate it: python scripts/finetune/generate_open5e_qa.py")
        return 1
    corpus_dirs = [Path(d) for d in (args.corpus_dir or [str(ROOT / "data/corpus/saga")])]
    missing = [str(d) for d in corpus_dirs if not d.is_dir()]
    if missing:
        print(f"Corpus directory not found: {', '.join(missing)}")
        return 1

    passages = [r["context"] for r in _read_jsonl(qa) if r.get("context")]
    seen = _seen_questions(Path(args.finetune_dir), Path(args.quiz))
    print(f"{len(passages)} passage rows, {len(seen)} seen questions")

    items, report = devset.build_dev_set(
        passages, seed=args.seed, seen_questions=seen,
        unseen_names=_unseen_in_corpus(corpus_dirs),
    )

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")

    print(f"{report['passages']} unique passages")
    for name, r in report["templates"].items():
        print(f"  {name:<30} {r['chosen']:>3} of {r['candidates']} candidates")
    print(f"  {'unanswerable':<30} {report['unanswerable']:>3}")
    print(f"Dropped as already seen: {report['dropped_seen']}")
    print(f"Wrote {report['items']} items to {out}")
    print(f"sha256 {sha256_file(out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
