# Hallucination metrics in the baseline suite (A8)

Design note for roadmap item A8. Status: **accepted** (2026-12-27), all decisions in §7 as
proposed. A8a, the first PR, implements §2–§5. Source: [hallucination_plan.md](hallucination_plan.md)
Part 1.

## 1. Goal

The quiz scores keyword recall. A response passes when it contains half its keywords, even if
the rest of it is invented, and a correct "I don't know" scores zero. So no current metric shows
whether a change makes Saga invent less. A8 adds metrics that do:

- they are computed per response from text alone (response, injected context, question, gold
  answer), with no model and no judge;
- they are deterministic, so stored baseline files can be rescored;
- they are reported by `compare` next to the existing metrics.

The plan's oracle-context diagnostic (`no_ctx` / `retrieved` / `oracle`) and its dev set from
held-out `open5e_qa` need these metrics. They come in A8b (§6).

## 2. What the model was shown

Scoring an answer against "the context" means the context the prompt actually carried. That is
not the same as the retrieved excerpts: `PromptBuilder` trims the context block to fit
`max_context_tokens` (512 for Saga), so a long excerpt can be cut mid-sentence. The tiny model
in the tests, with its short sequence length, keeps only "A grappled cre" of a one-sentence
excerpt.

- `PromptBuilder.context_ids(prompt_ids)` returns the context block of a built prompt.
- `InferenceEngine.respond()` sets `engine.last_context` to the decoded block, or `""` when the
  prompt has none (pure chat, or the retrieval threshold tripped).
- `eval_quiz` stores it per result as `context` (`None` for engines without the attribute).
- Baseline items store it once per item: retrieval doesn't depend on the seed.

This adds about 2 KB per item, about 100 KB per baseline file.

## 3. Metrics per response

Implemented in `grimoire_ai/llm/eval/grounding.py`.

**Content tokens** are:

- numbers, with the leading `+` dropped (`+3` and `3` are the same claim), signs kept,
  thousands separators removed;
- dice expressions, normalized (`d20` → `1d20`), with a modifier counted as a separate number;
- stems (the corpus's own Porter stemmer) of words that are not stopwords and have at least
  three letters, plus all-caps acronyms of two letters (AC, HP, CR).

Tokens that also occur in the question don't count, so restating the question earns nothing.
The plan said "stemmed nouns". Without a part-of-speech tagger, verbs and adjectives count too,
so the rate measures lexical support, not support of noun phrases specifically.

| Metric | Definition | Undefined when |
|---|---|---|
| `supported_token_rate` | Share of content tokens that occur in the injected context | no content tokens |
| `number_precision` | Share of numbers and dice expressions that occur in the context **or** the gold answer | no numbers |
| `fabricated_citations` | Count of page references (`PHB p. 268`, `p. 12`, `page 94`) and `(emphasis mine)`/`(emphasis added)` that don't occur in the context | never |
| `abstained` | See below | never |
| `words` | Whitespace-separated words, for the length breakdown | never |
| `context_injected` | Whether the prompt carried a context block | never |

With no context, every content token is unsupported. That is intended: answering a domain
question from the weights of a 25M model is the hallucination path (finding 2 of the plan).
`context_rate` in the aggregates shows how often it happened.

**Abstention.** A response is an abstention when all of these hold:

1. it opens with one of a fixed list of phrases (`I can't find`, `I don't know`,
   `I'm not sure`, `I don't have`, `my sources don't`, and their variants);
2. the phrase isn't followed by "if" or "whether";
3. it states no number or dice expression;
4. it is at most 25 words long.

Rules 2–4 come from the stored outputs. On production's last five stored quiz runs, every
response that started with one of these phrases was a forum opener followed by an answer ("I
don't know if this is the first time, but it's more likely to be able to sneak attack…"). Counting
those as abstentions would lower the wrong-answer rate for the wrong reason. C7's fixed reply,
`grounding.ABSTENTION_STRING`, is an abstention under these rules.

## 4. Outcome per item

Each quiz item can carry `"answerable": false` (A3's unanswerable items). The default is
answerable.

| | Abstained | Passed | Otherwise |
|---|---|---|---|
| Answerable | `wrong_abstain` | `correct_answer` | `wrong_answer` |
| Unanswerable | `correct_abstain` | `wrong_answer` | `wrong_answer` |

An abstention counts as an abstention even when it happens to contain a keyword. On answerable
items, `wrong_answer` includes incomplete answers, not only false ones, because "pass" is still
keyword recall ≥ 0.5. The **wrong-answer rate** is the headline hallucination number. Until A3
adds unanswerable items, it is 1 minus the correct-answer and wrong-abstain rates.

## 5. In the baseline file and in `compare`

- **Suite version 2.** Version 1 baselines aren't compared with version 2 ones (the existing
  rule). None is committed yet; A1c writes production's first baseline under version 2.
- **Per item:** `context`, plus `words`, `supported_token_rate`, `number_precision`,
  `fabricated_citations`, `abstained`, `context_injected` and `outcome`, as scalars on greedy
  items and as per-seed lists on sampled items.
- **Aggregates:** `runs.<quiz run>.aggregate.grounding` holds the means of the metrics above,
  `citation_rate`, `abstention_rate`, `context_rate`, the four outcome rates, and `by_length`
  (supported-token rate and number precision for ≤16, 17–32 and >32 words). The length
  buckets follow USTM-1's finding that most of its glitches were in the second sentence of
  18–28 word replies. For the sampled run the aggregates are pooled over every (item, seed)
  response.
- **`compare`:** for both quiz runs, `wrong_answer_rate` (lower is better),
  `supported_token_rate`, `number_precision` and `citation_rate` (lower is better). Each is a
  paired bootstrap over items, with sampled items averaged over seeds first. They are **not
  primary metrics**: they appear in the table with a verdict but don't enter the Holm family or
  the ship rule (§7, decision 1). The rows are left out when either baseline lacks the fields.

**Measured so far** (scorer only, no model run): production's last five stored quiz runs from
August, 245 responses, all without a corpus attached:

| Metric | Value |
|---|---|
| Responses with a page citation | 12.7% (`PHB p. 204`, `DMG p. 157`, `page 2103`, …) |
| Number/dice precision against the gold answer alone | 7.3% |
| Responses over 32 words | 226 of 245 |

The supported-token rate is meaningless there (no context), and those runs predate A1's
agent-as-shipped quiz. The real numbers come with A1c.

## 6. Implementation plan

| PR | Scope | Who runs it |
|---|---|---|
| A8a | `grounding.py`; context capture in `PromptBuilder`, `InferenceEngine` and `eval_quiz`; suite version 2 with per-item fields and aggregates; `compare` rows; tests | Code and unit tests |
| A8b | Dev set: 200–300 held-out `open5e_qa` examples with their gold context, checked against the fine-tune mix; a context mode on the suite (`retrieved`, `no_ctx`, `oracle`) for the three-way diagnostic; a `rescore` command that recomputes §3–§4 on a stored baseline | Code and unit tests |
| A8c | The oracle diagnostic on production: three runs, and the log row that decides between Part C and Part D first | Maintainer (GPU) |

A1c (production's baseline) can run any time after A8a. It then has the grounding fields from
the start.

**Go/no-go for A8.** The metrics are deterministic and tested (A8a). Then a hand check: on 30
responses from production's A1c baseline, the maintainer labels each response's numbers and
names as supported or not. The scorer has to agree on at least 90% of the labels before any
grounding metric is promoted to primary or used to tune C7, C9 or C10.

## 7. Decisions (accepted 2026-12-27)

1. **Not primary at first.** The grounding metrics have no noise band yet (A2) and haven't been
   checked against hand labels (§6). They are reported with verdicts but can't make or block a
   ship. Promote `wrong_answer_rate` to primary after the hand check and A2.
2. **Lexical content tokens, no tagger** (§3). No new dependency; the rate is a lexical-support
   proxy.
3. **Gold answer supports numbers, not tokens** (§3). Copying from the context is what the
   supported-token rate measures; a correct number from the weights is still correct.
4. **Strict abstention rule** (§3). It misses some real abstentions that run long or start
   differently, rather than count forum openers. C7 and D8 will produce the fixed string, which
   the rule always matches.
5. **Context stored in the baseline** (§2), about 100 KB per file, so the metrics can be
   recomputed without a GPU.
