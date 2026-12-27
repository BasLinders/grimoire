# hallucination metrics in the baseline suite

Baselines written by `scripts/eval/baseline.py run` now score every quiz response for grounding,
against the context the prompt actually carried: the supported-token rate (the share of the
answer's numbers, dice expressions and content words found in the injected context),
number/dice precision (found in the context or the gold answer), fabricated page citations,
abstention, and a four-way outcome (correct answer, correct abstention, wrong answer, wrong
abstention). Quiz items can be marked `"answerable": false`, where an abstention is the right
answer. Each quiz run's aggregate gets a `grounding` section with these rates and a breakdown by
answer length. `compare` reports the wrong-answer rate, supported-token rate, number precision
and citation rate per quiz run. These rows are not primary metrics and don't decide the ship rule.

The suite version is now 2: baselines written before this change can't be compared with new ones;
re-run them. `InferenceEngine.last_context` holds the context text the last `respond()` call put
in the prompt, and `PromptBuilder.context_ids()` extracts it from a built prompt. Scorers are in
`grimoire_ai.llm.eval.grounding`. Design: `docs/hallucination_metrics.md`.
