# Dev sets

Sets for fitting and tuning: thresholds, decoding settings, diagnostics. The quiz
(`scripts/eval/data/saga_quiz.jsonl`) is the test set and is never fitted (roadmap ground rule 3).

## `open5e_dev.jsonl`

300 questions for the hallucination metrics (roadmap A8b; design in
[`docs/hallucination_metrics.md`](../../docs/hallucination_metrics.md) §8): 255 about fields of
Open5e SRD monsters and spells that the fine-tune data never asked about, each with the gold
context that answers it, and 45 unanswerable questions about invented monsters and spells.

Fields: `user`, `assistant` (reference answer), `keywords`, `gold_context` (empty for
unanswerable items), `answerable`, `template`, `entity`.

Rebuild (needs `data/finetune/open5e_qa.jsonl` and the corpus in `data/corpus/saga/`):

    python scripts/eval/build_dev_set.py

Use with the baseline suite:

    python scripts/eval/baseline.py run --agent saga --quiz evals/dev/open5e_dev.jsonl --context-mode oracle --seeds 0-4

## License

The gold contexts and answers include material taken from the System Reference Document 5.1
("SRD 5.1") by Wizards of the Coast LLC, available at
https://dnd.wizards.com/resources/systems-reference-document. The SRD 5.1 is licensed under the
Creative Commons Attribution 4.0 International License, available at
https://creativecommons.org/licenses/by/4.0/legalcode.
