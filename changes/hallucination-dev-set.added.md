# hallucination dev set and context modes for the baseline suite

`evals/dev/open5e_dev.jsonl` is a 300-question dev set for tuning and diagnostics (the quiz stays
the test set): 255 questions about Open5e SRD monsters and spells, each with the gold context that
answers it, on fields the fine-tune data never asked about, and 45 unanswerable questions about
invented monsters and spells, where the right answer is an abstention. Rebuild it with
`python scripts/eval/build_dev_set.py`.

`scripts/eval/baseline.py run --context-mode {retrieved,no_ctx,oracle}` sets what each quiz
question gets: the agent's retrieval (default, unchanged), no context, or the item's gold
context. Run all three on the dev set to see whether retrieval or the model's reading is the
bottleneck; the commands are in the script's docstring. `compare` accepts files with different
modes, says so, and never reports a ship for them. `InferenceEngine.respond()` takes
`context_override=` to inject given text instead of retrieving (`""` for none). Unanswerable quiz
items (`"answerable": false`) now pass only on a correct abstention. Design:
`docs/hallucination_metrics.md` §8.
