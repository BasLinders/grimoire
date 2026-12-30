# fallback tiers for BM25 retrieval

An agent with `"retrieval": {"backend": "fts5"}` can split its files into tiers searched in order:

```json
"retrieval": {
    "backend": "fts5",
    "tiers": [
        {"name": "rules", "include": ["srd_*.txt", "open5e_*.txt"]},
        {"name": "forum", "include": ["rpg_se_*.txt"], "fallback_below": 8.0}
    ]
}
```

A file belongs to the first tier whose patterns match its name (case-insensitive, after
`corpus_include`); files in no tier are not indexed. The first tier is always searched. A later
tier is searched only when the best BM25 score so far is below its `fallback_below`, and its
passages then go ahead of the weaker ones already found. Invalid tiers are refused when
`agents.json` loads. Without `tiers`, retrieval is unchanged, and existing `fts5` databases stay
valid.

Baselines written by `scripts/eval/baseline.py` record the agent's tiers, and `compare` treats a
change of tiers as a change of retrieval. `scripts/eval/eval_retrieval_dev.py --registry PATH
[--agent KEY]` scores an agent's retrieval exactly as its registry configures it.
`evals/agents/saga-fts5-no-stubs.json` is a measurement registry with the 5etools bestiary stubs
left out of the rules tier.
