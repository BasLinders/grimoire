# Baselines

One file per measured checkpoint, written by `python scripts/eval/baseline.py run`. Each records
how the checkpoint was measured (suite version, seeds, decoding settings, corpus, code commit) and
every per-question result, so two baselines can be compared item by item:

    python scripts/eval/baseline.py compare evals/baselines/<candidate>.json --markdown

Without a second file, `compare` uses the baseline of the checkpoint `agents.json` points at.
Files are committed: a ship decision cites them. Design: `docs/eval_baseline.md`.
