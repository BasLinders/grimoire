"""Build D8's retrieval-shaped fine-tune data and the two candidate mixes (roadmap D8a).

Design: ``docs/raft_data.md``. Writes, to ``--out-dir``:

- ``open5e_raft.jsonl``: every ``open5e_qa.jsonl`` question plus the new field
  templates, each with a context built from the ``fts5`` retriever over the
  rules files (gold passage among distractors, or distractors only with the
  abstention string as target), trimmed to the 512-token window.
- ``combined_v3_dehedged_d8a.jsonl`` (D8-A): production's mix with its
  ``open5e_qa`` rows replaced by ``open5e_raft``.
- ``combined_v3_dehedged_d8b.jsonl`` (D8-B): D8-A with the ``context`` field
  removed from every other (forum) row.
- ``d8_manifest.json``: seed, input and output hashes, counts by template and
  outcome, so the files can be rebuilt and checked byte for byte.

Refuses to write anything when a generated question also occurs in the dev
set or the quiz, or when the mix doesn't contain every ``open5e_qa`` row.

Usage::

    python scripts/finetune/build_raft_data.py

Then validate and fine-tune both candidates (commands in ``docs/raft_data.md`` §5)::

    python scripts/finetune/validate_finetune_data.py --data data/finetune/combined_v3_dehedged_d8a.jsonl \\
        --vocab data/tokenizer/bpe.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

#: Saga's rules files, the retrieval tier distractors come from.
RULES_INCLUDE = ("srd_*.txt", "open5e_*.txt", "5etools_*.txt", "dnd_*.txt", "encounter_*.txt", "dice_*.txt")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def split_mix(mix: list[dict], qa: list[dict]) -> tuple[list[dict], int]:
    """The mix without its ``open5e_qa`` rows, and how many were removed."""
    keys = {(r["user"], r["assistant"]) for r in qa}
    rest = [r for r in mix if (r.get("user"), r.get("assistant")) not in keys]
    return rest, len(mix) - len(rest)


def without_context(rows: list[dict]) -> list[dict]:
    return [{k: v for k, v in r.items() if k != "context"} for r in rows]


def overlaps(questions: list[str], others: list[str]) -> list[str]:
    from grimoire_ai.llm.eval.devset import normalize_question

    seen = {normalize_question(q) for q in others}
    return sorted({q for q in questions if normalize_question(q) in seen})


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--qa", default=str(ROOT / "data/finetune/open5e_qa.jsonl"))
    ap.add_argument("--mix", default=str(ROOT / "data/finetune/combined_v3_dehedged.jsonl"),
                    help="Production's fine-tune mix (default: combined_v3_dehedged.jsonl).")
    ap.add_argument("--corpus-dir", default=str(ROOT / "data/corpus/saga"))
    ap.add_argument("--vocab", default=str(ROOT / "data/tokenizer/bpe.json"))
    ap.add_argument("--dev", default=str(ROOT / "evals/dev/open5e_dev.jsonl"))
    ap.add_argument("--quiz", default=str(ROOT / "scripts/eval/data/saga_quiz.jsonl"))
    ap.add_argument("--out-dir", default=str(ROOT / "data/finetune"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    from grimoire_ai.agents.registry import AgentRegistry
    from grimoire_ai.corpus import fts
    from grimoire_ai.llm.data import raft
    from grimoire_ai.llm.eval.baseline import corpus_manifest
    from grimoire_ai.llm.eval.devset import Passage
    from grimoire_ai.llm.tokenizer.bpe import BytePairEncoder

    sys.path.insert(0, str(ROOT / "scripts/eval"))
    from eval_retrieval_dev import corpus_files  # noqa: E402

    qa_path, mix_path, out_dir = Path(args.qa), Path(args.mix), Path(args.out_dir)
    qa = read_jsonl(qa_path)
    passages = [Passage(c) for c in dict.fromkeys(r["context"] for r in qa)]
    questions = raft.existing_questions(qa) + [q for p in passages for q in raft.new_questions(p, args.seed)]
    print(f"{len(passages)} passages, {len(questions)} questions")

    dev_questions = [r["user"] for r in read_jsonl(Path(args.dev))]
    quiz_questions = [r.get("user") or r.get("question") or "" for r in read_jsonl(Path(args.quiz))]
    for label, others in (("dev set", dev_questions), ("quiz", quiz_questions)):
        found = overlaps([q.user for q in questions], others)
        if found:
            print(f"Refusing: {len(found)} question(s) also in the {label}, e.g. {found[:3]}")
            return 1
    print(f"0 questions overlap the dev set ({len(dev_questions)}) or the quiz ({len(quiz_questions)})")

    mix = read_jsonl(mix_path)
    rest, removed = split_mix(mix, qa)
    if removed != len(qa):
        print(f"Refusing: the mix holds {removed} of the {len(qa)} open5e_qa rows; is --mix production's mix?")
        return 1

    files = corpus_files(Path(args.corpus_dir), list(RULES_INCLUDE))
    corpus = fts.FtsCorpus.from_files(files, AgentRegistry._cache_path(files, "fts", "sqlite"))
    encode = BytePairEncoder.load(args.vocab).encode
    started = time.perf_counter()
    examples, report = raft.build_raft_data(questions, corpus, encode, args.seed)
    print(f"{report['examples']} examples ({report['negatives']} negatives) in "
          f"{time.perf_counter() - started:.0f} s; outcomes {report['outcomes']}")

    outputs = {
        "open5e_raft.jsonl": examples,
        "combined_v3_dehedged_d8a.jsonl": rest + examples,
        "combined_v3_dehedged_d8b.jsonl": without_context(rest) + examples,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in outputs.items():
        write_jsonl(out_dir / name, rows)
        print(f"Wrote {out_dir / name} ({len(rows)} rows)")

    manifest = {
        "design": "docs/raft_data.md",
        "seed": args.seed,
        "settings": {
            "max_seq_len": raft.MAX_SEQ_LEN, "negative_share": raft.NEGATIVE_SHARE,
            "passages_per_context": raft.PASSAGES_PER_CONTEXT, "distractor_pool": raft.DISTRACTOR_POOL,
            "fts_index_version": fts.INDEX_VERSION, "rules_include": list(RULES_INCLUDE),
        },
        "inputs": {
            "qa": {"path": qa_path.name, "sha256": sha256_file(qa_path), "rows": len(qa)},
            "mix": {"path": mix_path.name, "sha256": sha256_file(mix_path), "rows": len(mix)},
            "vocab_sha256": sha256_file(Path(args.vocab)),
            "corpus": corpus_manifest(files, ROOT),
        },
        "report": report,
        "outputs": {
            name: {"rows": len(rows), "sha256": sha256_file(out_dir / name)} for name, rows in outputs.items()
        },
    }
    (out_dir / "d8_manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    print(f"Wrote {out_dir / 'd8_manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
