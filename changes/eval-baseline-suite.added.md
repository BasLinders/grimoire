# pinned eval suite with baseline files and paired comparison

`scripts/eval/baseline.py run --agent saga [--checkpoint PATH]` measures an agent as `agents.json`
builds it (corpus, CRAG, generation config), with a candidate checkpoint swapped in, and writes
`evals/baselines/<name>.json`: the checkpoint's hash, suite version, seeds, decoding settings,
corpus manifest, code commit and every per-question result. The suite runs the quiz greedy once
and at the agent's sampling settings over 10 seeds (`--seeds`), plus the retrieval hit rate.

`scripts/eval/baseline.py compare CANDIDATE.json [REFERENCE.json] [--markdown]` compares two
baselines question by question: per metric the paired difference with a 95% bootstrap interval
(exact McNemar test for pass/fail), a verdict, and the ship rule (a Holm-corrected win on a
primary metric and no regression). The reference defaults to the baseline of the checkpoint
`agents.json` points at.

`AgentRegistry.build_engine` takes a `checkpoint=` override and `AgentRegistry.corpus_files()`
lists an agent's corpus files. Design: `docs/eval_baseline.md`.

Quiz numbers from this suite are not comparable with earlier quiz runs: the quiz now runs with
the agent's retrieval, as in chat, where earlier runs usually had no corpus attached.
