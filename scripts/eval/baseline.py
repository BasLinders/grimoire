"""Pinned eval suite: write a baseline file, or compare two (roadmap A1).

Design: docs/eval_baseline.md. Measures the agent as agents.json builds it
(corpus, CRAG, generation config), with a candidate checkpoint swapped in.

Usage
-----
Baseline of the agent's own (production) checkpoint:

    python scripts/eval/baseline.py run --agent saga

Baseline of a candidate, measured as the agent it would replace:

    python scripts/eval/baseline.py run --agent saga \\
        --checkpoint checkpoints/finetune/my-candidate/step_0013213.pt

Compare a candidate with production (found by the checkpoint hash
agents.json points at), as a table for the roadmap's log row:

    python scripts/eval/baseline.py compare evals/baselines/my-candidate.json --markdown

Oracle diagnostic on the dev set (roadmap A8b): the same checkpoint with
no context, with its retrieval and with the gold passage, then two compares:

    python scripts/eval/baseline.py run --agent saga --quiz evals/dev/open5e_dev.jsonl --context-mode no_ctx --seeds 0-4
    python scripts/eval/baseline.py run --agent saga --quiz evals/dev/open5e_dev.jsonl --seeds 0-4
    python scripts/eval/baseline.py run --agent saga --quiz evals/dev/open5e_dev.jsonl --context-mode oracle --seeds 0-4
    python scripts/eval/baseline.py compare evals/baselines/<name>-open5e_dev.json evals/baselines/<name>-no_ctx-open5e_dev.json --markdown
    python scripts/eval/baseline.py compare evals/baselines/<name>-oracle-open5e_dev.json evals/baselines/<name>-open5e_dev.json --markdown

A/A check of the procedure (roadmap A2): production with other seeds against
its own baseline must show no difference.

    python scripts/eval/baseline.py run --agent saga --seeds 10-19 --name production-aa
    python scripts/eval/baseline.py compare evals/baselines/production-aa.json \\
        evals/baselines/<production>.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if hasattr(sys.stdout, "reconfigure"):
    # Progress lines contain non-ASCII; a redirected stdout on Windows would
    # otherwise default to cp1252 and fail partway through a run.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

DEFAULT_DIR = ROOT / "evals" / "baselines"
DEFAULT_QUIZ = ROOT / "scripts" / "eval" / "data" / "saga_quiz.jsonl"


def parse_seeds(text: str) -> list[int]:
    """'0-9' or '0,3,5' or '7' → list of seeds."""
    seeds: list[int] = []
    for part in text.split(","):
        part = part.strip()
        if "-" in part:
            lo, hi = (int(x) for x in part.split("-", 1))
            if hi < lo:
                raise argparse.ArgumentTypeError(f"bad seed range: {part}")
            seeds.extend(range(lo, hi + 1))
        elif part:
            seeds.append(int(part))
    if not seeds or len(set(seeds)) != len(seeds):
        raise argparse.ArgumentTypeError(f"seeds must be non-empty and distinct: {text}")
    return seeds


def _cmd_run(args: argparse.Namespace) -> int:
    from grimoire_ai.agents.registry import AgentRegistry
    from grimoire_ai.llm.eval import baseline as bl
    from grimoire_ai.llm.eval.quiz import load_quiz
    from grimoire_ai.llm.eval.retrieval import SAGA_QUERIES

    git = bl.git_state(ROOT)
    if git["dirty"] and not args.allow_dirty:
        print("Tracked files have uncommitted changes; a baseline must name the code that "
              "produced it. Commit first, or pass --allow-dirty (recorded in the file).")
        return 1

    registry = AgentRegistry(args.registry)
    cfg = registry.get(args.agent)
    checkpoint = (
        Path(args.checkpoint) if args.checkpoint
        else Path(args.registry).resolve().parent / cfg.checkpoint
    ).resolve()
    name = args.name or checkpoint.parent.name
    if not args.name and args.context_mode != "retrieved":
        name += f"-{args.context_mode}"
    if not args.name and Path(args.quiz).resolve() != DEFAULT_QUIZ.resolve():
        name += f"-{Path(args.quiz).stem}"
    out = Path(args.out_dir) / f"{name}.json"
    if out.exists() and not args.overwrite:
        print(f"{out} exists; pass --overwrite or choose another --name.")
        return 1

    print(f"Building agent '{args.agent}' with {checkpoint} …")
    engine = registry.build_engine(args.agent, quantize=args.quantize, checkpoint=checkpoint)
    if engine.corpus is None and cfg.corpus_dirs:
        print("The agent's corpus did not load; refusing to measure an ungrounded agent.")
        return 1
    print(f"Device: {engine.device}")

    quiz = load_quiz(args.quiz)
    runs = bl.run_suite(
        engine, quiz, SAGA_QUERIES, cfg.gen_config, seeds=args.seeds, on_progress=print,
        context_mode=args.context_mode,
    )
    baseline = bl.build_baseline(
        name=name, runs=runs, registry=registry, agent_key=args.agent,
        checkpoint_path=checkpoint, quiz_path=args.quiz,
        queries=SAGA_QUERIES, seeds=args.seeds, repo_root=ROOT, device=engine.device,
        context_mode=args.context_mode,
    )
    bl.write_baseline(out, baseline)
    agg = runs["quiz_sampled"]["aggregate"]
    print(f"\nWrote {out}")
    print(f"  greedy pass rate   {runs['quiz_greedy']['aggregate']['pass_rate']}")
    print(f"  sampled pass rate  {agg['pass_rate']} (seed sd {agg['pass_rate_seed_sd']})")
    print(f"  sampled token F1   {agg['token_f1']}")
    ret = runs["retrieval"]
    print(f"  retrieval hit rate {ret['aggregate']['hit_rate'] if ret else 'not measured (no corpus)'}")
    g = agg["grounding"]
    print(f"  sampled wrong-answer rate     {g['wrong_answer_rate']}")
    print(f"  sampled supported-token rate  {g['supported_token_rate']}")
    print(f"  sampled number/dice precision {g['number_precision']}")
    print(f"  sampled citation rate         {g['citation_rate']}")
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    from grimoire_ai.agents.registry import AgentRegistry
    from grimoire_ai.llm.eval import baseline as bl

    candidate = bl.load_baseline(args.candidate)
    if args.reference:
        ref_path = Path(args.reference)
    else:
        registry = AgentRegistry(args.registry)
        prod = Path(args.registry).resolve().parent / registry.get(args.agent).checkpoint
        found = bl.find_baselines_for_checkpoint(
            args.baselines_dir, bl.sha256_file(prod), exclude=[args.candidate],
        )
        matching = bl.default_reference(
            found, candidate, bl.agent_fields(registry.get(args.agent)),
        )
        if not matching:
            print(f"No baseline in {args.baselines_dir} of production as agents.json configures "
                  f"it ({prod}, the candidate's quiz and context mode). "
                  f"Run: python scripts/eval/baseline.py run --agent {args.agent}")
            if found:
                print("Measured on production's checkpoint with other settings (name one as "
                      "REFERENCE):\n  " + "\n  ".join(str(f) for f in found))
            return 1
        if len(matching) > 1:
            print("Several baselines match production; name the reference explicitly:\n  "
                  + "\n  ".join(str(f) for f in matching))
            return 1
        ref_path = matching[0]
    reference = bl.load_baseline(ref_path)
    try:
        result = bl.compare(candidate, reference, resamples=args.resamples)
    except ValueError as e:
        print(e)
        return 1
    if args.markdown:
        print(result.to_markdown())
    else:
        for m in result.metrics:
            flag = "*" if m.primary else " "
            print(f"{flag} {m.metric:<36} Δ {m.diff:+.4f} ({m.low:+.4f}, {m.high:+.4f})  "
                  f"p {m.p_value:.3f}  {m.verdict}{' (Holm)' if m.holm_rejected else ''}"
                  f"{'  ' + m.note if m.note else ''}")
        for note in result.notes:
            print(f"note: {note}")
        print(f"\nwin: {result.win}  regression: {result.regression}  ship: {result.ship}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--registry", default=str(ROOT / "agents.json"), metavar="PATH")
    sub = p.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="Run the suite and write a baseline file.")
    run.add_argument("--agent", default="saga")
    run.add_argument("--checkpoint", default="", metavar="PATH",
                     help="Candidate checkpoint (default: the agent's own).")
    run.add_argument("--name", default="", help="File name (default: the checkpoint's folder).")
    run.add_argument("--quiz", default=str(DEFAULT_QUIZ), metavar="JSONL")
    run.add_argument("--seeds", type=parse_seeds, default=list(range(10)),
                     help="Sampled-run seeds, e.g. 0-9 (default) or 10-19.")
    run.add_argument("--out-dir", default=str(DEFAULT_DIR), metavar="DIR")
    run.add_argument("--overwrite", action="store_true")
    run.add_argument("--allow-dirty", action="store_true",
                     help="Allow uncommitted changes to tracked files (recorded as dirty).")
    run.add_argument("--quantize", action="store_true")
    run.add_argument("--context-mode", default="retrieved", choices=("retrieved", "no_ctx", "oracle"),
                     help="Context for the quiz runs: the agent's retrieval (default), none, or "
                          "each item's gold_context (the oracle diagnostic, with the dev set).")

    cmp_ = sub.add_parser("compare", help="Paired comparison of two baseline files.")
    cmp_.add_argument("candidate", metavar="CANDIDATE.json")
    cmp_.add_argument("reference", nargs="?", default="", metavar="REFERENCE.json",
                      help="Default: the baseline of the agent's production checkpoint.")
    cmp_.add_argument("--agent", default="saga")
    cmp_.add_argument("--baselines-dir", default=str(DEFAULT_DIR), metavar="DIR")
    cmp_.add_argument("--resamples", type=int, default=10_000)
    cmp_.add_argument("--markdown", action="store_true", help="Table for the roadmap's log row.")

    args = p.parse_args(argv)
    return _cmd_run(args) if args.command == "run" else _cmd_compare(args)


if __name__ == "__main__":
    sys.exit(main())
