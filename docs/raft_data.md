# Retrieval-shaped fine-tune data (D8)

Design note for roadmap item D8. Status: **accepted** (2026-12-27), decisions in §9 as proposed;
D8a implemented (§5). Source:
[hallucination_plan.md](hallucination_plan.md) Part 4, with the priority A8c set.

## 1. Goal

Teach the model to read the passage it is given and answer the question that was asked, or say
the passage doesn't answer it.

A8c showed it does neither. With the gold passage in the prompt (`oracle`), production answers
5.5% of dev items, no better than with retrieval (7.3%). It answers in one of its five trained
Open5e templates (AC, HP, CR, type, speed) whatever the question asks: "Which conditions is a
Steam Mephit immune to?" gets "A Steam Mephit has an armor class of 10." It abstains on none of
the 45 unanswerable items. Better retrieval (C3a: hit@5 98% on the dev set) can't help a reader
that doesn't read.

## 2. What the current fine-tune data teaches

Production (`general-expansion-v1-dehedged`) was fine-tuned on `combined_v3_dehedged.jsonl`:
140,945 examples, 13,213 steps at a peak learning rate of 5e-5 (read from the checkpoint's
scheduler state; `finetune_saga.py`'s defaults otherwise, about 1.5 epochs at batch 4 × 4
accumulation). Measured for this note:

| Source | Examples | Share | What `context` holds |
|---|---|---|---|
| `general_se_qa_dehedged` | 60,000 | 42.6% | Another forum answer to the same question (67%), or a leading slice of the target's own answer (33%) |
| `saga_se_qa` | 77,740 | 55.2% | The same (71% / 29%) |
| `open5e_qa` | 3,205 | 2.3% | The monster's or spell's full Open5e entry |

"Same answer" means the context shares a run of six words with the target. Every example has a
context. So in about 68% of the mix the context is related but doesn't contain the target, in
about 30% the target copies it, and in 2.3% the target restates one field of it, always one of
the same ten fields. That fits what A8c saw: the model copies something from the passage, or
writes its own answer, and the question decides neither.

Two more findings:

- **13% of the Open5e examples never train.** `ConversationDataset` truncates the whole sequence
  at 512 tokens from the end. For about 410 of the 3,205 Open5e examples (12.9%), the big monsters, the
  context alone fills the window, so question and answer are cut and the example is dropped.
  At inference, `PromptBuilder` trims the context instead and keeps the question. Across the whole
  mix, 0.3% are dropped this way (a 3,000-example sample).
- **The fine-tune never shows a passage that doesn't answer.** No example has an abstention as
  its target, and none has a context about a different entity than the question.

## 3. Design

### 3.1 Open5e examples with retrieved contexts (RAFT)

A new generator replaces `open5e_qa.jsonl` in the mix with `open5e_raft.jsonl`. It works
offline from the 641 passages (322 monsters, 319 spells) the dev set is also built from, and
from the `fts5` backend (C3a) over Saga's rules files.

For each question about entity *E*:

1. **Gold passage:** the `fts5` chunk of *E*'s Open5e entry that contains the answer. It's what
   the retriever would return: up to 1,200 characters, led by *E*'s heading.
2. **Distractors:** the top results of `FtsCorpus.query(question)`, minus every chunk that
   mentions *E* by name (in any source, also without a leading possessive: the SRD renamed
   "Nystul's Magic Aura" to "Arcanist's Magic Aura") and every chunk that contains the answer.
   Same-entity chunks from other sources (the 5etools stubs, or another edition's values) could
   hold the answer or contradict it.
3. **Positive example (83%):** gold passage at position 1 or 2 (equal odds), distractors filling
   the other positions, joined with a space as `PromptBuilder` joins them, then trimmed to the
   token budget (§3.4). If the trim would cut the answer, the gold passage moves to position 1.
   Target: the short answer.
4. **Negative example (17%):** distractors only. Target: `ABSTENTION_STRING` ("I can't find
   that in my sources."), the string A8's metrics and C7 use.

Each question is drawn as positive or negative once, by seeded hash. The share is within the
plan's 15–20%; RAFT likewise keeps the gold passage in only part of its examples. A negative always has a context. So the abstention is
learned as "the passage doesn't say", and doesn't spread to prompts without retrieval (the
production configuration, and the quiz).

### 3.2 More question types per passage

The model needs to see many fields asked about, so that the question picks the field. The ten
existing templates stay (their `open5e_qa` questions and answers are kept as they are, with new
contexts). New templates, with two or three phrasings each:

| Monsters | Spells |
|---|---|
| Size; alignment; hit dice; speed by mode ("How fast can X fly?"); darkvision and other senses except passive Perception; one skill bonus; damage resistances; a named trait's first sentence ("What does the Aboleth's Amphibious trait do?"); Multiattack | Concentration; ritual; at higher levels |

Estimate: about 2,800 new questions, so about 6,000 examples in all, 17% of them negatives
(open5e_qa had 3,205). Every answer is one sentence that restates the field, read off the passage, so it's
correct by construction (ground rule 8).

### 3.3 The dev set stays a held-out test

The dev set's ten templates (`devset.TEMPLATE_COUNTS`: passive Perception, ability scores,
attack bonus, save DC, languages, damage and condition immunities, spell components, saving
throw, damage dice) never appear in the training data. The generator refuses them by name, and
a test checks every generated question against the dev questions (normalized) and the quiz.
Unanswerable training questions are about real entities with the gold removed. The dev set's
unanswerable items use invented names, so abstention on them measures transfer, not recall.

The dev set's passages are the training passages. The training examples ask other questions
about them. So the dev set measures whether the model reads a field it was never asked about,
in a passage it has seen. The passages were in pretraining as well.

Some new templates are structurally close to the dev templates: damage resistances to damage
immunities, skills to languages. They're other fields, so this is the transfer the dev set is
meant to measure, but they make it easier (§9, decision 3).

### 3.4 Pre-trimmed to the budget

The generator trims each context with the production tokenizer so that question, context,
answer and the five framing tokens fit in 512 tokens. No example is dropped or cut in training,
and the context looks like the one `PromptBuilder` builds at inference. The difference is the
answer's length, a few tokens: inference trims to 512 for the prompt alone.

### 3.5 Forum contexts (a second candidate)

The forum rows' sibling-answer contexts teach that a context is something to write next to,
not to read. That is the opposite of what 3.1 teaches, in 97.7% of the mix. Changing them in
the same run would confound the two effects, so D8b trains two candidates:

- **D8-A:** production's mix with `open5e_qa` replaced by `open5e_raft`. Forum rows unchanged.
- **D8-B:** D8-A with the `context` field removed from every forum row. Forum answers are then
  learned the way production serves them today, without a context block, and every example
  with a context is one whose context answers or abstains.

Both run from the same pretrain checkpoint (`general_expansion_v1/step_0015259.pt`) with
production's recipe (13,213 steps, peak learning rate 5e-5, `finetune_saga.py` defaults).

## 4. Measurement

New registry `evals/agents/saga-fts5.json`: Saga with `"retrieval": {"backend": "fts5"}` over
the six rules patterns, CRAG off (its thresholds are Jaccard values until C3c), passed to
`baseline.py --registry`. Runs (all by the maintainer, GPU):

| Run | Checkpoint | Registry | Data | Mode |
|---|---|---|---|---|
| R0 | production | `saga-fts5.json` | dev set | `retrieved` |
| R1, R2 | D8-A, D8-B | `saga-fts5.json` | dev set | `retrieved` |
| R3, R4 | D8-A, D8-B | `agents.json` | dev set | `oracle` |
| R5, R6 | D8-A, D8-B | `agents.json` | quiz | as configured (no retrieval) |

References: production's dev `oracle` baseline (A8c), R0, and production's no-retrieval
baseline (#239).

**D8 works if a candidate:**

1. beats production in `oracle` on the dev set (pass rate, Holm-corrected), so it reads the
   passage;
2. beats R0 in `retrieved`, so that holds with real retrieval;
3. abstains correctly on some of the 45 unanswerable items in `retrieved`, and on at most 10% of
   the answerable ones (wrong-abstain rate), so it doesn't learn to refuse everything;
4. doesn't regress on the quiz without retrieval (no significant drop, ground rule 1).

Points 1–3 come from the dev set, which is fitted on, so they decide D8 but don't ship it. The
quiz decides shipping. A candidate that meets 1–4 but doesn't win on the quiz without retrieval
becomes C3c's reader: C3c then measures it with `fts5` retrieval on the quiz against the
no-retrieval baseline. If both candidates meet the criteria, the better one in `retrieved`
goes on. A negative result is recorded either way (ground rule 4).

## 5. Implementation plan

| PR | Scope | Who runs it |
|---|---|---|
| D8a | `grimoire_ai/llm/data/raft.py` (templates, gold chunk, distractors, negatives, trim), `scripts/finetune/build_raft_data.py` (writes `open5e_raft.jsonl`, the D8-A and D8-B mixes and a manifest with counts and hashes; checks overlap with the dev set and the quiz), `evals/agents/saga-fts5.json`, tests | Code and unit tests |
| D8b | R0 first (also C3c's first data point), the two fine-tunes, R1–R6; results and decision | Maintainer (GPU) |

The fine-tune data isn't committed (`data/finetune/` isn't tracked). The manifest records
the generator's seed and the input hashes, so the files can be rebuilt byte for byte.

**D8a as built.** From the 641 passages, 5,844 questions (3,205 kept from `open5e_qa`, 2,639
new), 5,634 examples:

| Outcome | Count |
|---|---|
| Positive, gold passage first | 2,930 |
| Positive, gold passage second | 1,854 |
| Negative (distractors only, abstention target) | 850 (15.1% of the examples) |
| Dropped: a negative whose every retrieved passage names the entity | 205 |
| Dropped: no chunk of the entry holds the answer's numbers | 5 |

Contexts are 385 tokens at the median and 495 at most. All 5,634 examples pass through
`ConversationDataset` at 512 tokens unchanged, the longest at exactly 512. The share of
negatives lands below the 17% drawn because a negative needs a passage that doesn't name its
entity. Two builds give the same files. New templates, examples after drops: size 303,
alignment 301, hit dice 315, speed by mode 171, senses 217, skill 135, damage resistances 62,
trait 233, Multiattack 120; concentration 315, ritual 315, at higher levels 50.

Found while building: the `fts5` chunker gave a chunk under a sub-heading only that heading,
so the 5etools "## Traits" section of the Stone Giant never named the Stone Giant, and a
negative's context could answer its question without the name filter seeing it. Chunks now lead
with the whole heading path (`# Stone Giant`, `## Traits`; index version 2). The heading
column keeps the nearest heading only: with the whole path there, the 5× heading weight ranked
every sub-section of a monster above its Open5e stat block (hit@5 92.9%). As built, the dev
set's hit@1/3/5 is 78.4%/93.3%/98.4% (C3a: 76.9%/93.3%/98.4%).

**Commands for D8b** (maintainer, in order):

```bash
python scripts/finetune/build_raft_data.py

# R0: production with fts5 retrieval on the dev set
python scripts/eval/baseline.py --registry evals/agents/saga-fts5.json run --agent saga \
    --quiz evals/dev/open5e_dev.jsonl --seeds 0-4 --name general-expansion-v1-dehedged-fts5-open5e_dev

# The two candidates, production's recipe
python scripts/train/finetune_saga.py --checkpoint checkpoints/pretrain/general_expansion_v1/step_0015259.pt \
    --vocab data/tokenizer/bpe.json --data data/finetune/combined_v3_dehedged_d8a.jsonl \
    --output-dir checkpoints/finetune/d8a/ --total-steps 13213
python scripts/train/finetune_saga.py --checkpoint checkpoints/pretrain/general_expansion_v1/step_0015259.pt \
    --vocab data/tokenizer/bpe.json --data data/finetune/combined_v3_dehedged_d8b.jsonl \
    --output-dir checkpoints/finetune/d8b/ --total-steps 13213

# R1-R6, for X in a, b
python scripts/eval/baseline.py --registry evals/agents/saga-fts5.json run --agent saga \
    --checkpoint checkpoints/finetune/d8X/step_0013213.pt --quiz evals/dev/open5e_dev.jsonl --seeds 0-4 \
    --name d8X-fts5-open5e_dev
python scripts/eval/baseline.py run --agent saga --checkpoint checkpoints/finetune/d8X/step_0013213.pt \
    --quiz evals/dev/open5e_dev.jsonl --context-mode oracle --seeds 0-4 --name d8X-oracle-open5e_dev
python scripts/eval/baseline.py run --agent saga --checkpoint checkpoints/finetune/d8X/step_0013213.pt \
    --name d8X
```

## 6. Scope cuts

- **No SRD rules-text questions** (conditions, combat rules). Their answers are paragraphs, not
  fields, so they'd need hand-written or extractive targets. They're a follow-up once the field
  questions work.
- **No quote-first targets.** That's C8, measured against D8's plain targets.
- **No rebalancing** of Open5e against the forum data. Same steps, same sources; the plan's
  rebalance item comes after.
- **One distractor draw per question.** RAFT resamples distractors per epoch; at 1.5 epochs
  it hardly matters.

## 7. Risks

- **Over-abstention.** The model may learn to abstain whenever the passage is long or
  unfamiliar. The wrong-abstain criterion (§4, point 3) catches it; the negative share is the
  knob.
- **Quiz regression in D8-B.** Forum rows without context are new to it. The quiz criterion
  (§4, point 4) catches it; D8-A is the fallback.
- **Distractors from another edition.** Excluding every same-heading chunk handles exact names
  only. A distractor about "Red Dragon Wyrmling" for a question about "Young Red Dragon" stays,
  which is intended: it's a near miss, the case RAFT trains for.

## 8. Alternatives considered

- **Gold passage only, more templates.** It fixes the template problem, but not abstention or
  distractors, and the model never sees what retrieval gives it.
- **Distractors drawn at random** instead of from the retriever. They're easier to reject than
  real ones, so they don't teach what real retrieval needs.
- **Fixing the forum contexts by retrieving rules passages for them.** Those passages wouldn't
  answer forum questions either, so the model would learn to ignore context.

## 9. Decisions (accepted)

1. **Replace `open5e_qa` with RAFT examples** built with the `fts5` retriever: gold passage at
   position 1 or 2 among real distractors, 17% distractor-only negatives with the abstention
   string as target, contexts pre-trimmed to the 512-token budget.
2. **New field templates** (§3.2), with paraphrases, the dev templates excluded by name and by
   test.
3. **Keep the structurally close templates** (damage resistances, skills) in. They make the dev
   set's transfer test easier, but leaving them out would also remove fields Saga should be
   able to answer.
4. **Two candidates**, D8-A (Open5e only) and D8-B (also forum contexts removed), with
   production's recipe from the same pretrain.
5. **Decision rule** as in §4: the dev set decides whether D8 works, and the quiz decides
   whether it ships, or else D8 becomes C3c's reader.

## References

- Zhang, T. et al. (2024). *RAFT: Adapting Language Model to Domain Specific RAG*.
  arXiv:2403.10131.
- [hallucination_plan.md](hallucination_plan.md) Part 4 (D8), Part 3 (C7's abstention).
- [hallucination_metrics.md](hallucination_metrics.md) §8 (the dev set).
- [retrieval_fts5.md](retrieval_fts5.md) (the `fts5` backend).
