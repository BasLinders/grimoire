# Opt-in BM25 retrieval over SQLite FTS5

An agent in `agents.json` can set `"retrieval": {"backend": "fts5"}`: its corpus is then indexed
as paragraph passages of up to 1,200 characters, each led by its section heading, in an SQLite
FTS5 database (`{corpus_dir}/.cache/fts-<hash>.sqlite`), and ranked by BM25. The index is on
disk, so memory use doesn't grow with the corpus. Without the setting, or with `"lexical"`,
retrieval is the in-memory Jaccard index as before; any other value is refused when
`agents.json` loads. BM25 scores aren't Jaccard scores, so CRAG thresholds tuned for the lexical
backend don't carry over. No agent in the repository uses it yet.

`scripts/eval/eval_retrieval_dev.py` measures a backend offline on the hallucination dev set:
hit@1/3/5, latency and top-1 score quantiles, no model needed.

`scripts/eval/baseline.py compare` without a reference now picks the baseline of production's
checkpoint measured on the candidate's quiz, in its context mode and with the agent settings
`agents.json` has now, instead of refusing whenever production's checkpoint has more than one
baseline.

A passage under a sub-heading is led by the whole heading path (`# Stone Giant` then
`## Traits`), so every passage names its subject. Databases built before this change are rebuilt
on first use.
