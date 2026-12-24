# Plan: cut hallucinations in Saga

Status: proposal, 2026-12-24; updated 2026-12-25 with lessons from USTM-1 ([Part 6](#part-6-lessons-from-ustm-1)).
Read against `BasLinders/grimoire` at commit `2ea8d9f`.
Fits the [roadmap](roadmap.md)'s ground rules (measured against production, paired comparisons, test set never
fitted, no bulk LLM-generated text). New items get IDs that slot into the roadmap (A8, C6, C7, D8, D9).

## 0. The premise

Production is `small-25M`. A 25M-parameter model cannot reliably store tens of thousands of
D&D facts in its weights, and no training trick at this budget changes that much. Every
real win against hallucination comes from making Saga a **reader**: find the right passage, copy
from it, and refuse when there isn't one. The plan is ordered by that.

Hallucination has three separable causes, and each needs its own fix:

| Cause | What it looks like | Where it's fixed |
|---|---|---|
| **Retrieval miss** | The right passage never reaches the prompt | Part 2 |
| **Reader failure** | The passage is there; the model ignores it or garbles it | Parts 3 and 4 |
| **No abstention** | Nothing relevant was found; the model answers anyway | Part 3 |

Today the eval can't tell these apart, so Part 1 comes first.

## What I found in the code that bears on this

1. **Retrieval is lexical Jaccard** on stemmed 4-grams for Saga. The semantic index is stale
   (73 of about 1,469 files embedded, roadmap A4) and the reranker is off by default.
2. **When retrieval fails, Saga answers from its weights.** The router sends a below-threshold
   query to pure chat. For a 25M model answering a domain question, that is the hallucination path
   by design.
3. **The fine-tune never shows the model a hard context.** `open5e_qa` always gives the
   *correct* passage, and `saga_se_qa` gives another answer to the *same* question. There are no
   distractor passages and no examples where the context lacks the answer. So the model learns
   "the context is always right and always relevant", which is false at inference.
4. **Decoding favours invention.** Temperature 0.8, top-k 50, and repetition penalty 1.3 on
   generated tokens. The penalty discounts an entity name the second time it's needed, which
   pushes the model toward a substitute ("Fireball is a fireball spell, not a fireball spell").
5. **Fabricated citations** such as "(PHB p. 268)" and "Dearing Game (PHB p.286)" appear in the
   stored outputs. They come from Stack Exchange answer style in the fine-tune targets.
6. **The quiz scores keyword recall, not truthfulness.** An answer can pass with an invented
   sentence next to the keywords, and a correct "I don't know" scores zero.

---

## Part 1. Measure hallucination itself (do first)

### A8. Hallucination metrics in the baseline suite ☐ ✎

Add to the A1 suite, computed per item from the stored responses:

- **Supported-token rate.** Share of the answer's content tokens (numbers, dice expressions,
  capitalised names, stemmed nouns, with the question's own words removed) that appear in the
  injected context. Low means the model is inventing. Cheap, deterministic, no judge model.
- **Number/dice precision.** Of the numbers and dice expressions in the answer (`+3`, `2d6`,
  `15 ft`, `CR 5`), the share that appear in the context or the gold answer. These are the
  highest-cost hallucinations for a rules assistant, and they are easy to check exactly.
- **Fabricated-citation rate.** Regex for `PHB p.`, `DMG p.`, `page \d+`, `(emphasis mine)`.
- **Abstention, scored properly.** With A3's unanswerable items (below), report correct-answer,
  correct-abstain, wrong-answer and wrong-abstain separately. The headline hallucination number
  is **wrong-answer rate**, not pass rate.
- **Broken down by answer length.** Report the supported-token rate and number/dice precision
  per length bucket (for example ≤16, 17–32, >32 words). USTM-1 found 90% of its glitches in the
  second sentence of 18–28 word replies. If Saga shows the same pattern, cap `max_new_tokens`
  for fact questions, and D8's short targets get a direct measurement.

### A3 (extended). Grow the quiz, with gold passages and unanswerable items

The roadmap already has A3 (≥200 items, gold source file). Two additions:

- Store the **gold passage** (the span that answers it), not just the file. This enables the
  oracle run below and recall@k for Part 2.
- Add about 15% **unanswerable** items: in-domain questions whose answer is not in the corpus
  (third-party monsters, made-up spell names, rules from editions not scraped). The right output
  is an abstention.

Cheap stopgap while A3 is written: hold out 200 to 300 `open5e_qa` examples that are not in the
fine-tune mix. They already carry a byte-exact gold context and a template-derived answer. Use
them as a **dev** set only (ground rule 3 still applies to the real quiz).

### The decisive diagnostic: oracle-context run ☐

Run the suite three ways on the same items:

| Run | Context given | Tells you |
|---|---|---|
| `no_ctx` | none | what the weights know |
| `retrieved` | what production retrieves | what users get |
| `oracle` | the gold passage | the reader's ceiling |

- `oracle` much better than `retrieved` → **retrieval is the bottleneck**, prioritise Part 2.
- `oracle` barely better than `no_ctx` → **the reader is the bottleneck**, prioritise Part 4.
- Both gaps small → the eval or the model is the limit, and the cheap levers won't move it.

This costs one eval run and decides where the next month goes. Do it before anything else.

---

## Part 2. Get the right passage into the prompt

Each item is measured by recall@1, recall@5 and MRR against A3's gold passages, then by the
`retrieved` quiz run.

### C6. BM25 instead of Jaccard ☐

Jaccard on 4-gram sets ignores term rarity and favours short passages. BM25 is the standard
lexical baseline, it's a few dozen lines (or `rank_bm25`), and it's often a large recall jump over
set overlap. Keep stemming. Recalibrate CRAG's thresholds afterwards, since they assume Jaccard
scores.

### A4. Rebuild the semantic index and try hybrid retrieval ☐ (already on the roadmap)

- Rebuild the index on all files.
- Hybrid: reciprocal-rank fusion of BM25 and the model's own embeddings (ground rule 6). Fusion
  is robust when one retriever is weak, and the 25M model's embeddings may be weak.
- Turn on the cross-encoder reranker over the fused top 20 and measure it. It's an external
  model, but a small one, and it only reorders.

### Chunking and context budget ☐

- Smaller passages (one stat block, one rule paragraph, about 150 to 300 tokens) so the answer
  isn't diluted in a long chunk. Open5e passages already have natural boundaries.
- Compare top-1 with top-3 in the prompt. Small models are easily distracted; top-1 often wins
  when the reranker is good.
- Put the best passage last, nearest the question.

---

## Part 3. Inference changes (no training, cheap)

### C7. Abstain instead of free-generating ☐

When the agent router has judged the query in-domain but retrieval (after CRAG and corrective
retry) has nothing above the lower threshold, return a fixed reply such as "I can't find that in
my sources." instead of generating from the weights. Off-domain chat keeps the pure-chat path.

This trades coverage for precision, which is the right trade at 25M. Expect the largest single
drop in wrong-answer rate from this item, and check correct-answer rate doesn't fall more than
the noise band. Tune the threshold on the dev set, never the quiz.

### Decoding ablation ☐

One sweep, all on the dev set first, then the paired quiz:

| Setting | Values |
|---|---|
| temperature | greedy, 0.3, 0.5, 0.8 (current) |
| repetition_penalty | 1.0, 1.1, 1.3 (current), with the loop guard kept on as the backstop |
| top_k / top_p | 50 / 0.9 (current), 20 / 0.8 |
| reference point | temperature 0.5, top_p 0.85, repetition_penalty 1.12 (USTM-1's tuned setting) |

My expectation is that greedy or 0.3 with penalty 1.0 to 1.1 and the loop guard lowers
number/dice hallucination noticeably. The loop guard was built for exactly the loops the penalty
was covering. USTM-1 came to the same kind of setting by hand (moving from top-k 25 at
temperature 0.65 to the reference point above). Run it as one extra row; it's not evidence for
Saga on its own.

### C1e. Best-of-N with a grounding score ☐ (already on the roadmap)

Sample N=4 to 8, pick the answer with the highest supported-token rate (A8's metric is the
scorer). Reuses A8 directly, and it's independent of the C1c kNN-LM result. Cost is N times
generation, acceptable for a 25M model.

### C1c/C1d. kNN-LM go/no-go ◐ (already on the roadmap)

Scoped kNN-LM is a copy bias toward the retrieved passage, which is the right shape for this
problem. Its value depends on Part 2: it can't help when the passage is wrong. Run C1d's ablation
after C6 and A4, not before.

---

## Part 4. Teach the model to read (fine-tune data)

This is the largest lever if the oracle diagnostic says the reader is the bottleneck. It's
fine-tune only, so a run is hours, not days.

### D8. Retrieval-shaped fine-tune data (RAFT-style) ☐ ✎

Rebuild the `context` field of the fine-tune examples so it looks like what inference produces:

- **Mix with distractors.** For `open5e_qa`, put the gold passage among 1 to 2 passages the actual
  retriever returns for the question (shuffled position). The model learns to pick the right one.
- **Negatives that abstain.** About 15 to 20% of examples get only distractor passages, and the
  target is the same fixed abstention string as C7. This is the only way a model learns to say
  "the passage doesn't say".
- **Short extractive targets.** For fact questions, targets that restate the field from the
  passage ("The Troll's AC is 15 (natural armor).") and nothing more.
- **Abstention trained in, not only applied at inference.** USTM-1 teaches its model to deflect
  factual questions without inventing anything, and doesn't rely on a runtime check alone. C7
  handles the case where retrieval finds nothing. The negative examples above cover the case
  where retrieval finds *something irrelevant*, which C7's threshold can't catch.

Reference: Zhang et al. 2024, *RAFT: Adapting Language Model to Domain Specific RAG*
(arXiv:2403.10131), which shows distractor training is what makes small models robust to noisy
retrieval. All data stays template- and corpus-derived, so ground rule 8 holds.

### D9. Strip invented-citation patterns from fine-tune targets ☐

Extend `dehedge_finetune_data.py`: remove or rewrite page references ("PHB p. 268"),
"(emphasis mine)" and "The rules on X state:" framings in `assistant` fields unless the exact
text is in that example's context. The model can't verify page numbers, so it shouldn't learn
to produce them. Measured by A8's citation rate.

Make it a **validator**, not a one-off clean-up: a check that every fine-tune build runs. It
rejects or flags any `assistant` target with a citation pattern that isn't in that example's
context, and reports how many it caught. USTM-1 works the same way: a strict validator rejects
any reply that mentions AI or hardware, and caps on repeated phrases and duplicate openers run
while the data is built. The cap on repeated phrases is worth copying for `saga_se_qa`'s forum
stock phrases.

### Rebalance the mix toward grounded examples ☐

Raise the share of `open5e_qa` (with D8 contexts) relative to `saga_se_qa`, whose targets are
opinionated forum answers. Keep enough general conversation for fluency. One or two ratios,
measured, not a sweep.

### C1f. DPO on grounded vs ungrounded answers ⏸ (already parked)

Only after D8. Preference pairs come free from best-of-N: highest vs lowest supported-token
rate for the same prompt. Stays parked until D8's plain fine-tune is measured.

USTM-1's warning: its SimPO run on pairs picked by a heuristic collapsed the model. It answered
7 of 18 stress prompts with one catch-all phrase, and validation loss got worse (1.38 to 1.61).
Pairs picked by best-of-N scores are close to such heuristic pairs. If C1f restarts, plan for:

- at least 5,000 pairs, with the supported-token gap between chosen and rejected above a
  minimum, not just "highest vs lowest";
- a KL or NLL term on the chosen answer with weight ≥ 0.5;
- a learning rate about 10 times lower than the fine-tune's;
- a check for collapse: share of distinct replies on a fixed prompt set, before and after.

---

## Part 5. Pretraining (slow, smaller expected gain for hallucination)

These help fluency and a little parametric recall, but they don't fix grounding. Do them in
parallel with Parts 2 to 4 only if GPU time is free.

- **2 to 3 epochs over the domain tiers** of the 470M-token corpus (from the USTM-1 comparison).
  Small models keep improving well past one epoch at this data size. USTM-1 saw about 5,800
  training tokens per parameter (900M tokens, 155K parameters); `small-25M` sees about 19 per
  epoch.
- **B1a post-hoc EMA** of existing checkpoints: free, often a small loss improvement.
- **B1b WSD schedule**: makes multi-epoch runs and checkpoint selection cheaper. USTM-1's split
  is a starting point: 2% warmup, 78% stable, 20% cosine decay to 0.02× peak. The trainer
  currently decays to 0.1× peak.
- **B1e Muon**: USTM-1 measured 0.061 lower validation loss than AdamW at the same token count
  (Muon on 2D hidden matrices, AdamW on embeddings, norms and gates). That's one data point at
  155K parameters, enough to move B1e ahead of B1d. It helps fluency, not grounding.
- **Pretrain in the prompt format.** Some open5e passages rendered as `<SEP> passage <SEP> <USR> q
  <AST> a` during the late stage of pretraining, so the context-reading pattern isn't new at
  fine-tune time.

Not recommended for hallucination: moving to `medium-85M` before the corpus supports it,
architecture changes from Part B, or bulk LLM-generated data.

For the next from-scratch pretrain only: the tied embedding table is a third of `small-25M`.
Vocab 16,384 × d_model 512 is about 8.4M of 25M parameters. USTM-1 uses a 768-token vocabulary
and a factorized embedding (32 projected to 64). A smaller vocabulary or a factorized embedding
would free capacity for the transformer blocks. It needs a new tokenizer and a full retrain, so
it isn't worth doing for its own sake. Decide it when a new pretrain is planned anyway.

---

## Order and go/no-go

| Step | Items | Cost | Go/no-go |
|---|---|---|---|
| 1 | A8 metrics, dev set from held-out `open5e_qa` | 1 to 2 PRs, no GPU | Metrics deterministic and tested on stored outputs |
| 2 | Oracle diagnostic (3 runs) | One eval run | Decides whether step 3 or step 4 goes first |
| 3 | Decoding ablation, C7 abstention | Config plus a small PR, eval runs | Wrong-answer rate down outside the noise band, correct-answer rate not down |
| 4 | C6 BM25, A4 index + hybrid + reranker, chunking | 2 to 3 PRs, eval runs | recall@5 up on gold passages, then quiz |
| 5 | D8 RAFT data, D9 citation strip, rebalance | 2 PRs, one fine-tune run each | `retrieved` closes toward `oracle`; abstention correct on unanswerables |
| 6 | C1e best-of-N, C1c/C1d kNN-LM | Already in flight | Per roadmap |
| 7 | A3 full quiz (≥200, gold passages, unanswerables) | Hand work, can run alongside 3 to 5 | Needed before claiming any win under about 18 points |
| 8 | Part 5 pretraining items | Days of GPU | Only after 3 to 5 are measured |

**What I'd expect, honestly.** Steps 3 to 5 are where plausible real wins are: abstention and
decoding for precision within days, retrieval and RAFT data for coverage within a few weeks. I'd
not expect pretraining changes at 25M to visibly move hallucination. With the 49-item quiz, only
effects above about 18 points are detectable, so until A3 lands, judge on the dev set and the A8
rates over many sampled seeds, and treat quiz deltas below that as ties.

---

## Part 6. Lessons from USTM-1

[USTM-1](https://github.com/Mingaycat/USTM-1) (Apache-2.0) is a 155,472-parameter chat model
that runs on a Casio fx-9750GIII calculator. Compared with `small-25M` it has about 160 times
fewer parameters but saw more tokens: 3 epochs over 300M unique tokens (900M in all), against
Saga's 470M-token corpus. Read on 2026-12-25 from its README, `config.json`, `src/model.py`,
`docs/ARCHITECTURE_AND_PRETRAINING.md` and `docs/POSTTRAINING_TSUNDERE_PLAN.md`; its training
scripts, tokenizer file and on-device sampler were not read.

**Caveats.** USTM-1 is a single-author project, and all its numbers are self-reported. Its evals
are perplexities on held-out splits of its own data, plus a hand-set stress test of 18 prompts.
It is a chit-chat persona model that doesn't try to be factual, and it reports no factuality
metric. Its gains are in fluency, so treat them as reasons to try something, not as expected
effects on Saga's hallucination rates.

### Taken into this plan

| Lesson from USTM-1 | Where it went |
|---|---|
| Scope out facts and train refusals in ("not a factual, math, or coding assistant"; deflects without inventing facts) | Supports §0 and C7; D8's negative examples now say why both are needed |
| Length drives glitches: 90% in the second sentence of 18–28 word replies; short replies were its biggest gain | A8 length breakdown; D8 short targets |
| Tuned decoding: temperature 0.50, top_p 0.85, repetition penalty 1.12 | Extra row in the decoding ablation |
| SimPO on heuristic pairs collapsed the model | Conditions on C1f |
| Data built behind validators and phrase caps | D9 becomes a validator |
| 3 epochs, WSD 2/78/20 to 0.02×, about 5,800 tokens per parameter | Part 5 epochs and B1b |
| Muon beat AdamW by 0.061 validation loss | Part 5, B1e moved ahead of B1d |
| 768-token vocabulary with factorized embedding; Saga's embedding is a third of its parameters | Part 5, note for the next from-scratch pretrain |
| Loss on assistant tokens only in fine-tuning | Already done: `ConversationDataset` masks the whole prompt (context and user turn) with -100 |

### Not taken

- **Looped weight-shared layers (4 layers × 2 passes), Kimi delta attention, no positional
  encoding, mHC and AttnRes residuals.** These were chosen to fit 92 KB of flash. Part 5 already
  rules out architecture changes for hallucination. QK-norm, which USTM-1 also uses, is already
  B1c.
- **MXFP4 W4A8 quantization-aware training.** Only matters on hardware like a calculator.
  USTM-1 reports it acts as a regularizer (a negative QAT gap in fine-tuning), but that's one
  self-reported result.
- **Fine-tune data generated by an LLM (Gemma 4, DeepSeek).** Against ground rule 8.
- **Its eval method.** Perplexity on splits of the training pipeline's own output can't detect
  hallucination. Keep the A1 paired suite and A8.
