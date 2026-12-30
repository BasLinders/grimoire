# Roadmap

The plan of record for Grimoire's model, retrieval, data and release work. **Every PR updates this
document:** set the status of the items it touches and add a row to the
[progress log](#progress-log).

It replaces the phase tables in [PLAN.md](history/PLAN.md) and the status tables of the topic plans
([architecture_optimization.md](history/architecture_optimization.md),
[inference_optimization.md](history/inference_optimization.md),
[speed_optimization.md](history/speed_optimization.md), [KNN_LM.md](KNN_LM.md),
[corpus_index_scaling.md](corpus_index_scaling.md), [tools.md](tools.md)) and the open items of
[expansion_PLAN.md](history/expansion_PLAN.md), [training_PLAN.md](history/training_PLAN.md),
[known_bugs.md](known_bugs.md) and [SESSION_HANDOFF.md](history/SESSION_HANDOFF.md). Those documents stay
as design notes and history; their open items now live in Parts A–E below. What shipped before
this roadmap is summarized in [§10](#shipped-before-this-roadmap).

Status: ☐ open · ◐ in progress · ☑ done · ⏸ parked.

## 1. Goal and context

**Goal.** Grimoire aims to be the best-in-class small, from-scratch, retrieval-grounded language
model engine: a model that runs on consumer hardware, answers from its corpus rather than from
invention, and whose every quality claim is measured against a pinned baseline with its noise
stated. Grimoire competes on grounding and on the rigor of its measurement, not on parameter
count.

**Context.** Own BPE tokenizer, a decoder-only transformer (GQA or MLA, RoPE, SwiGLU, RMSNorm;
presets `small-25M`, `medium-85M`, `large-250M`), pre-train and fine-tune pipelines, LoRA, and a
hybrid lexical + semantic retrieval layer with reranking, CRAG and constrained decoding. One agent,
Saga (D&D 5e rules, encounter math, probability). Last release v3.0 (2026-08-17).

- **Production:** `checkpoints/finetune/general-expansion-v1-dehedged/step_0013213.pt`, on the
  `general_expansion_v1` pretrain (`small-25M`). Quiz, 5 seeds: pass rate 21.6%, keyword recall
  13.7%, token F1 0.223.
- **Corpus:** about 470M tokens, about 94% of the 20:1 target for `small-25M`.

Three gaps motivate this plan:

- **Measurement.** The quiz has 49 items: at a 21.6% pass rate the 95% interval is about ±11.5
  points from item sampling alone, before generation noise. Results live in loose `.txt` files in
  the repo root and in `data/eval/` (gitignored); there is no pinned baseline, no recorded noise
  band, and ship decisions are made by reading tables by eye (Part A).
- **Open quality levers** in model, retrieval and data, scattered over a dozen documents
  (Parts B–D).
- **Releases.** `pyproject.toml` says `0.1.0` while the releases say v3.0, tags are spelled
  `V1.0` / `v2.0` / `v3.0`, and release notes are written after the fact from the commit log
  (Part E).

## 2. Ground rules

These apply to every item.

1. **Measured against production.** A change that can alter model output, retrieval or training
   data reports its result against the pinned baseline (A1) with the same seeds and settings. It
   ships only with a clear win on at least one metric and no regression outside the noise band
   (A2) on the others.
2. **Paired comparisons.** Two checkpoints are compared on the same items: paired bootstrap or
   McNemar on the discordant items, not two independent means.
3. **The test set is never fitted.** `scripts/eval/data/saga_quiz.jsonl` (and its successor, A3)
   is never used to fit, tune or select anything. Dev sets used for fitting are checked for
   overlap with the fine-tune mix (as `fit_knn_gate.py --exclude` does).
4. **Negative results are recorded** in the progress log with the same care as wins (as Steps 8
   and 10 of [training_PLAN.md](history/training_PLAN.md) were).
5. **Design note first** for items marked ✎: goal, design, scope cuts against the source paper,
   how it will be measured, go/no-go criterion. Cite the papers.
6. **The model's own embeddings first.** Retrieval work optimizes `--encoder model`.
   MiniLM / MPNet are baselines to check against, not targets.
7. **Opt-in and backward compatible.** New architecture and decoding options default to off;
   existing checkpoints load unchanged. Breaking checkpoint, tokenizer or `agents.json`
   compatibility is a major version.
8. **Data provenance.** Public-domain or openly licensed sources only, official content
   separated from third-party content, no bulk LLM-generated text (see
   [expansion_PLAN.md](history/expansion_PLAN.md)).
9. **Heavy runs are the maintainer's.** Training, scrapes and full evals run on the maintainer's
   GPU. A PR that needs one includes the exact command; the result is posted in its log row.
10. **Small PRs**: one item, or one slice of one, per PR.

**Workflow.** One branch per PR, `<type>/<short-description>` (e.g. `feat/eval-baseline`),
created with the change; the PR title and body come with it. The maintainer commits, pushes and
merges.

- **Conventional titles** (from E2): `<type>(<scope>): <summary>`, e.g.
  `feat(eval): pinned baseline file (A1)`. Types: `feat`, `fix`, `perf`, `revert`, `docs`,
  `refactor`, `test`, `ci`, `build`, `chore`, `style`; `!` before the colon marks a breaking change.
- **Changelog fragments** (from E2): a PR with a change users can see adds one file to `changes/`.
- **Prose follows the numbers.** A log row or release note claims nothing its measured deltas do
  not support.

## 3. Evaluation contract

What "measured" means, in two tiers.

- **CI tier (automatic, every PR).** Deterministic and cheap: unit and integration tests, a
  tiny-model smoke train and eval with fixed expectations, decoding-guard and tokenizer
  round-trip tests, eval-harness determinism (A6).
- **Baseline tier (maintainer, per item).** The pinned suite (A1) on the candidate and on
  production with the same seeds: perplexity, per-tier validation loss, retrieval, quiz, scripted
  qualitative metrics (A5). The result is a committed JSON file and a delta table in the log row.

A baseline file records: checkpoint path and SHA-256, git commit, eval suite version, seeds,
generation config, corpus manifest hash (D6), and per metric the value, its noise band and the
paired interval against production.

## 4. Part A — Trust and measurement

Comes first; it applies to everything after.

### A1. Pinned eval suite and baseline file ◐ ✎

Design: [eval_baseline.md](eval_baseline.md) (accepted). PRs A1a (runner, file, paired
statistics) ☑, A1b (held-out documents, checkpoint provenance) ☐, A1c (production's baseline) ☑
(`evals/baselines/general-expansion-v1-dehedged.json`).

- `evals/baselines/<checkpoint-name>.json` committed, in the format of §3. Production gets the
  first one.
- `evaluate.py --baseline <file>` runs the suite and writes the candidate's file plus a paired
  delta table.
- The root `.txt` result files move to `evals/history/` or are deleted once their numbers are in
  a baseline file or the log.

### A2. Noise band and procedure check ☐

Per [eval_baseline.md](eval_baseline.md) §7:

- Seed-to-seed spread of each aggregate on production (10 seeds), stored in its baseline file.
- Synthetic check: paired intervals cover at about 95% and McNemar rejects at about 5% when there
  is no difference.
- Production against itself with seeds 10–19: `no difference` on every sampled metric; greedy
  runs identical.
- Known so far: Step 10's quiz comparison moved 0.4 points of pass rate between two checkpoints
  across 5 seeds, read as a tie.

### A3. Larger quiz with gold sources ☐ ✎

- 49 items cannot resolve differences under about 10 points. Grow to at least 200, split by
  category (rules, math, probability, lore), each with the corpus file that answers it.
- Gold sources enable a retrieval-hit metric on the quiz itself (the dropped `eval_factual.py`
  idea from [KNN_LM.md](KNN_LM.md)).
- Stays a test set (ground rule 3); a separate dev split for fitting.
- From [hallucination_plan.md](hallucination_plan.md): store the gold *passage*, not only the
  file, and add about 15% unanswerable in-domain items whose right answer is an abstention.
  Dev set for fitting: `evals/dev/open5e_dev.jsonl` (A8b), new questions on the `open5e_qa`
  passages, since production was fine-tuned on every `open5e_qa` row.

### A4. Retrieval eval on the model's own embeddings ☐

- Rebuild the stale semantic index (`data/corpus/saga/.semantic_index/`, 73 of about 1,469 files
  embedded).
- Beyond keyword-in-top-1 on 20 queries: recall@k and MRR on A3's gold sources.
- MiniLM and MPNet as baseline rows, including the open re-measurement of MiniLM at
  `--quiz-repetition-penalty 1.3`.

### A5. Scripted qualitative metrics ☐

- Hedge-phrase rate, forum-voice rate, raw markdown leak rate, repetition-loop rate and
  `copy_ratio` computed by script over `qualitative_check.py` / `compare_checkpoints.py` output,
  instead of hand counts.
- The hand read stays, as a check on the script.

### A6. CI tier ☐

- A tiny-model smoke train → fine-tune → eval in CI with pinned expectations.
- The harness gives identical results for identical seeds (determinism test).

### A7. RETRO validation loss excludes neighbors ☐

`evaluate()` drops the neighbor context for RETRO models, so their `val_loss` understates what
they do (known limitation of [architecture_optimization.md](history/architecture_optimization.md) #3).

### A8. Hallucination metrics in the baseline suite ◐ ✎

Design: [hallucination_metrics.md](hallucination_metrics.md) (accepted), from
[hallucination_plan.md](hallucination_plan.md) Part 1. PRs A8a (scorers, context capture, suite
version 2, `compare` rows) ☑, A8b (dev set, context modes) ☑, A8c (oracle diagnostic on
production) ☑, A8d (rescore) ☐. **Result (A8c):** the reader is the bottleneck, and
retrieval fails too; D8 goes first, after C3a. Supported-token rate,
number/dice precision, fabricated-citation rate, abstention scored as correct-answer /
correct-abstain / wrong-answer / wrong-abstain (headline: wrong-answer rate), each broken down by
answer length. Plus the oracle-context diagnostic (`no_ctx` / `retrieved` / `oracle`), which
decides whether retrieval (Part C) or the reader (Part D) goes first.

## 5. Part B — Model and training

### B1. Training-recipe bundle ☐ ✎

From [architecture_optimization.md](history/architecture_optimization.md) #6. Each knob is its own PR,
off by default, measured on `small-25M` against a same-steps control run.

- **B1a.** Post-hoc EMA over saved checkpoints (no training change). ☐
- **B1b.** WSD learning-rate schedule. ☐
- **B1c.** QK-norm. ☐
- **B1d.** Value residuals and per-head gating. ☐
- **B1e.** Muon / NorMuon optimizer. ☐ USTM-1 reports 0.061 lower validation loss than AdamW
  at 155K parameters ([hallucination_plan.md](hallucination_plan.md) Part 6); run before B1d.
- **B1f.** μP, transfer from `small-25M` to `medium-85M`. ☐

### B2. Training throughput ☐

From [speed_optimization.md](history/speed_optimization.md).

- **B2a.** A/B of `--compile-mode max-autotune` on real hardware (shipped in #185, unmeasured). ☐
- **B2b.** `batch_size` vs `accumulate_steps` rebalance (test protocol ready, #4). ☐
- **B2c.** Scoped MPS mixed precision and compile (#6). ⏸ No Apple Silicon hardware.

### B3. MLA export to GGUF ⏸

Still `NotImplementedError`; needs llama.cpp's `deepseek2` conventions checked against a real
binary.

### B4. Pruning / sparsity ☐

Low effort, modest gain at this scale; needs iterative prune + fine-tune recovery, measured
under A1.

### B5. Knowledge distillation ⏸

Needs a teacher model. Highest potential quality per parameter.

## 6. Part C — Retrieval and grounding

### C1. Scoped kNN-LM and best-of-N

Design: [KNN_LM.md](KNN_LM.md).

- **C1a.** `knn_lm.py` module. ☑ (#215)
- **C1b.** Sampler logit hook, `InferenceEngine(knn_lm=...)`. ☑ (#216)
- **C1c.** Gate fitting (`fit_knn_gate.py`): code ☑ (#217); go/no-go run ◐. **Go/no-go:** fused
  NLL below LM NLL on the held-out dev set, else stop the kNN track and check retrieval quality
  and key/query alignment.
- **C1d.** `evaluate.py` ablation: plain / +kNN / +BoN / +both, with `copy_ratio`. ☐
- **C1e.** Best-of-N with the grounding score. ☐ (stands on its own whatever C1c finds) Plus
  self-consistency: abstain when the samples disagree on the key fact
  ([hallucination_plan.md](hallucination_plan.md) Part 3).
- **C1f.** Preference tuning (DPO on a LoRA adapter). ⏸ Until C1d shows kNN or BoN helps, and
  after D8. Restart conditions from USTM-1's SimPO collapse in
  [hallucination_plan.md](hallucination_plan.md) (≥5,000 pairs, KL/NLL weight ≥ 0.5, about 10×
  lower LR, a check for collapse).

### C2. Semantic and LoRA retrieval in the live chat UI ☑

Listed as open in [expansion_PLAN.md](history/expansion_PLAN.md), but already wired:
`grimoire_ai/ui/chat_parts/loading.py` builds a `SemanticRetriever` on the model's own embeddings
(LoRA included, cached index with a freshness check) or on an external encoder.

### C3. Corpus index memory scaling ◐ ✎

Design: [retrieval_fts5.md](retrieval_fts5.md) (accepted), together with C6: SQLite FTS5 with
BM25, paragraph chunks led by their heading, tiers in `agents.json`. PRs C3a (backend) ☑, C3b
(tiers) ☑, C3c (thresholds, production switch) ☐, C3d (forum tier) ☐.

[corpus_index_scaling.md](corpus_index_scaling.md): `CorpusIndex` has no memory ceiling. Option 3
(disk-backed index, e.g. SQLite FTS5, build once and update) keeping the word-sharing candidate
narrowing. Eval works around it with `--corpus-limit`.

Measured 2026-12-27: about 112 bytes of RAM per byte of text on a sample of `data/corpus/saga/`,
so the full 538 MiB would need about 59 GiB. Neither the baseline suite nor chat could build
Saga's index on a 16 GB machine. Stopgap: `corpus_include` in `agents.json` limits Saga to its
70 rules and reference files (5.4 MiB, 0.23 GiB, 3 s). Then switched off for Saga altogether: its retrieval measured worse
than none on the quiz (12.0% against 20.8%), so C3c has to beat the no-retrieval baseline. FTS5 would also give BM25 ranking, so
this item and C6 can be one piece of work. The chat UI's semantic index (`RagIndex`, A4) still
indexes whole `corpus_dirs`.

### C4. Self-speculative decoding via MTP ☐ ✎

Use the MTP heads as the draft instead of a second model. Only if generation latency is measured
as the bottleneck.

### C5. Self-RAG ⏸

Needs reflection-token fine-tune data.

### C6. BM25 instead of Jaccard ☑

Merged into C3's track ([retrieval_fts5.md](retrieval_fts5.md)); done with C3a: the `fts5`
backend, opt-in. Production's switch is C3c.

Production's Saga retrieval is Jaccard on stemmed 4-grams, which ignores term rarity and favors
short passages. BM25 with stemming kept; CRAG thresholds recalibrated. Measured by recall@1/@5
and MRR on A3's gold passages. Then hybrid BM25 + own-embedding retrieval with reciprocal-rank
fusion and the reranker (A4). Design: [hallucination_plan.md](hallucination_plan.md) Part 2.

### C7. Abstain instead of free-generating ☐

When the router judges a query in-domain but retrieval (after CRAG and corrective retry) finds
nothing above the lower threshold, return a fixed abstention string instead of generating from
the weights. Off-domain chat keeps the pure-chat path. Threshold tuned on the dev set. Together
with the decoding ablation (temperature, repetition penalty, top-k/top-p). Design:
[hallucination_plan.md](hallucination_plan.md) Part 3.

### C8. Quote-first answers with copy-constrained decoding ☐

Fact answers as `Quote: "<span from the passage>"` then `Answer: ...`, trained through D8's
targets; during the quote, a logit mask (like `StatBlockConstraint`) allows only continuations
of a span in the injected passage. Depends on D8. Design:
[hallucination_plan.md](hallucination_plan.md) Part 4.

### C9. Confidence-based abstention ☐

Mean log-probability of an answer's content tokens as a second abstention signal next to C7's
retrieval score, with the threshold fitted on a reliability curve on the dev set; stop if it
doesn't separate right from wrong answers. Design: [hallucination_plan.md](hallucination_plan.md)
Part 3.

### C10. Verify and trim unsupported sentences ☐

Per-sentence check of numbers, dice and names against the injected passage with A8's scorer;
unsupported sentences dropped, abstention if nothing is left. An entailment model is a later,
optional step. Design: [hallucination_plan.md](hallucination_plan.md) Part 3.

## 7. Part D — Corpus and fine-tune data

### D1. Reweighted pretrain × dehedged fine-tune ◐

From [SESSION_HANDOFF.md](history/SESSION_HANDOFF.md). Never tried together: Step 8's reweighted pretrain
(`general_expansion_v3`, forum voice 0/6 before fine-tuning) with Step 10's
`general_se_qa_dehedged_v2.jsonl`.

- Pretrain rebuilt: `checkpoints/pretrain/general_expansion_v3/` is on disk. ☑
- Per-tier eval and qualitative check on it. ☐
- Fine-tune with the dehedged v2 data (`saga_se_qa.jsonl` and `open5e_qa.jsonl` undehedged). ☐
- Full comparison against production and a log row, win or not. ☐

### D2. Residual register drift ◐

[known_bugs.md](known_bugs.md): partly fixed by Step 9's dehedging; D1 is the next attempt. A5's
hedge and forum-voice rates measure it.

### D3. Stat-block markdown leak ☐

Raw `5etools_*` / `open5e_*` headings (`## Traits`) leaked into completions on the v3 pretrain.
Check whether production shows it (A5); if so, a markup cleaner like
`clean_stackexchange_markup.py` for the reference files.

### D4. Derived adventures in training ☐

`saga_derived/` sits outside `agents.json`'s `corpus_dirs`. Decide, then measure.

### D5. More curated Q&A pairs ☐

From [expansion_PLAN.md](history/expansion_PLAN.md)'s open decisions.

### D6. Data manifest ☐

Fine-tune and corpus files are gitignored and some are not reproducible from a clean clone
(`saga_se_qa.jsonl`). A committed manifest (file, source script and arguments, line count,
SHA-256) per training run, referenced by the baseline file (§3).

### D7. Malformed UTF-8 glyph ⏸

[known_bugs.md](known_bugs.md): the model sometimes predicts byte tokens that do not form valid
UTF-8 (mostly multi-byte punctuation), and decoding substitutes U+FFFD. A calibration signal, not
a decode bug; likely not code-fixable.

### D8. Retrieval-shaped fine-tune data (RAFT-style) ◐ ✎

Fine-tune contexts that look like inference: the gold passage among 1–2 retrieved distractors,
15–20% distractor-only examples with C7's abstention as target, short extractive targets for
fact questions. Template- and corpus-derived (ground rule 8). Design:
[raft_data.md](raft_data.md) (accepted), from [hallucination_plan.md](hallucination_plan.md)
Part 4. PRs D8a (generator) ☑, D8b (two fine-tunes and measurement) ☐.

Priority set by A8c: with the gold passage in the prompt the model answers 5.5% of dev items, no
better than with retrieval, because it answers in one of its five trained templates (AC, HP, CR,
type, speed) whatever the question asks. So the data needs many question types per passage, not
only distractors. **Constraint:** the dev set's ten question templates
(`grimoire_ai/llm/eval/devset.TEMPLATE_COUNTS`) stay out of the training data, or the dev set
stops measuring whether the model reads the question. Distractors come from the retriever that
will ship (C3a).

### D9. Citation validator for fine-tune targets ☐

Page references ("PHB p. 268"), "(emphasis mine)" and similar framings in `assistant` targets
that aren't in the example's context are stripped by `dehedge_finetune_data.py`, then checked
by a validator that runs on every fine-tune build. Measured by A8's citation rate.

### D10. Hallucination reports from the chat UI ☐

A "wrong" mark and optional correction in the chat UI's dataset builder. Marked answers feed the
dev set (never the quiz) and, corrected by hand, D8's training data.

## 8. Part E — Releases and repository

### E1. One version source and clean tags ☑

- One version: the literal `__version__` in `grimoire_ai/__init__.py`, set to `3.0.0` to match
  the last release. `pyproject.toml` declares the version dynamic and reads it from there
  (setuptools reads the literal without importing the package). `tests/test_version.py` keeps
  it that way.
- Tags `vMAJOR.MINOR.PATCH` from now on (`V1.0` stays as history).
- **Major:** checkpoint, tokenizer or `agents.json` incompatibility, a removed CLI flag or public
  name. **Minor:** new opt-in features, a new production checkpoint. **Patch:** fixes.

### E2. Conventional titles and changelog fragments ☑

- `changes/<slug>.<kind>.md`, kinds `breaking`, `removed`, `changed`, `deprecated`, `added`,
  `fixed`, plus `model` for a new production checkpoint (with its baseline file).
- `tools/changelog.py` `check` / `build <version>` assembling `CHANGELOG.md`; `build` also sets
  `__version__` (E1) and refuses a version that is not above the current one;
  `tests/test_changelog.py` runs `check`.
- CI checks the PR title and the fragment (titles `docs`, `refactor`, `test`, `ci`, `build`,
  `chore`, `style` need none).
- Releases as `chore(release): X.Y.Z`; procedure in `changes/README.md`.

### E6. Release 3.1.0 ☑

Fragments for what has landed since v3.0, written from the PRs (#204–#224): templated loop-guard
fix and production loop-guard config, dehedged production checkpoint (`model`), fine-tune
checkpoint auto-pruning, dehedge script, scripts reorganization into pipeline stages (`changed`),
kNN-LM module, sampler hook and gate fitting, the module splits (only where an import path
changed), the version fix. Then `build 3.1.0`, tag `v3.1.0`.

### E3. Archive the old plans ☑

Superseded plans and logs are in `docs/history/` (PLAN, the three optimization plans, PARAM_OPT,
expansion and training logs, the August session handoff), with the eval and comparison outputs
that sat in the repository root in `docs/history/eval-outputs/`. Live documents stay in `docs/`:
this roadmap, setup guides, useful commands, [known_bugs.md](known_bugs.md) (kept as the short
bug list) and the open design notes ([KNN_LM.md](KNN_LM.md),
[corpus_index_scaling.md](corpus_index_scaling.md), [tools.md](tools.md)).

### E4. `tools/` for cross-agent utilities ☐

From [tools.md](tools.md). The changelog script (E2) lives there too.

### E5. Windows test failures ☐

About 49 local failures on Windows are temp files still open on delete (`PermissionError`), not
regressions. Close the files, or add a Windows CI job once they pass.

### E7. Documentation site ☑

Zensical site at [baslinders.github.io/grimoire](https://baslinders.github.io/grimoire/), set up
as in `first-order-engine`: `mkdocs.yml`, `.github/workflows/docs.yml` (build on every PR and
push, deploy `main` to GitHub Pages), API reference for the main entry points with
mkdocstrings, `tools/check_docstrings.py`. Added here: `tools/check_site_links.py` for the links
`--strict` doesn't check. Docs and docstrings use American English.

## 9. Order

| Stage | Items | Why |
|---|---|---|
| 1 | E1, E2, this roadmap, E6 | Every later PR uses the workflow; E6 clears the backlog since v3.0 |
| 2 | A1, A2, A6 | Nothing else can be judged without a baseline and a noise band |
| 3 | C1c go/no-go, D1 | Already in flight (maintainer runs); their results are recorded in A1's format |
| 4 | A3, A4, A5 | Better instruments before the next round of model changes |
| 5 | C1d, C1e, D3, A7 | Grounding and data fixes, measured |
| 6 | B1a–B1c, B2a, B2b | Cheap training knobs, one at a time |
| 7 | C3, D4, D5, D6, E4, E5 | Scaling, data and hygiene |
| 8 | B1d–B1f, B4, C4 | Larger bets, each behind a design note |

Parked items (⏸) restart when their blocker clears.

The hallucination track (A8, C6–C10, D8–D10) has its own order and go/no-go points in
[hallucination_plan.md](hallucination_plan.md): A8 and the oracle diagnostic first (with stage
2), then decoding and C7, then C6/A4 or D8 depending on the diagnostic.

## 10. Shipped before this roadmap { #shipped-before-this-roadmap }

Details in the linked documents.

| Area | Shipped | Where |
|---|---|---|
| Foundation | BPE tokenizer, lexical retrieval, scraper, transformer and training pipeline, KV cache, instruction fine-tuning, conversation state, agent registry, SDPA / compile, semantic retrieval, retrieval router | [PLAN.md](history/PLAN.md) Phase 1 |
| Expansion | int8 quantization, gradient checkpointing, eval harness, math tool, LoRA, agent routing, persistent RAG index, GGUF export | [PLAN.md](history/PLAN.md) Phase 2 |
| Architecture | MLA, MTP, RETRO chunked cross-attention, grammar-constrained decoding, cross-encoder reranking, CRAG with corrective retry, curation, EntiGraph | [architecture_optimization.md](history/architecture_optimization.md) |
| Inference speed | Items 1–9 (#189–#197) | [inference_optimization.md](history/inference_optimization.md) |
| Training speed | Items 1, 2, 3 (opt-in), 5 | [speed_optimization.md](history/speed_optimization.md) |
| Data | Gutenberg and Stack Exchange expansion, dedup, sample weighting, markup cleanup, stratified validation, `wotc-srd` re-scrapes, general-content expansion, dehedging | [expansion_PLAN.md](history/expansion_PLAN.md), [training_PLAN.md](history/training_PLAN.md) |
| UI | Parameter auto-detection phases 1–6 | [PARAM_OPT.md](history/PARAM_OPT.md) |

**Not planned:** bulk LLM rephrasing of the corpus (ground rule 8); depth-chained MTP; a
web-search fallback for CRAG (local only); moving to `medium-85M` before the corpus supports its
20:1 target.

## 11. Done means

An item is ☑ when:

- code and tests are merged and CI is green;
- for anything that can change output: a baseline file and a paired delta table against
  production in the log row (ground rules 1–2), or the negative result recorded;
- its design note, if any, is updated with what was actually built and its scope cuts;
- a changelog fragment exists if users can see the change;
- this roadmap's status and progress log are updated.

## 12. Maintainer to-do

- Run C1c's gate fit and record go/no-go.
- Run D1's per-tier eval, fine-tune and comparison.

## 13. Progress log { #progress-log }

One row per PR, newest first.

| Date | Branch | Items | What changed |
|---|---|---|---|
| 2026-12-30 | `feat/fts5-retrieval-tiers` | C3b | Tiers for the `fts5` backend ([retrieval_fts5.md](retrieval_fts5.md), "C3b as built"). `agents.json`: `retrieval.tiers`, a list of `{name, include, fallback_below}` (`fts5` only; first tier without `fallback_below`, every later one with a number; unique names; unknown keys refused). A file belongs to the first tier whose patterns match it, after `corpus_include`; files in no tier aren't indexed and `corpus_files()` lists only tiered files. `FtsCorpus`: `Tier`, `file_tiers=` on `build`/`from_files`, the tier assignment stored in the database (changed assignment rebuilds; C3a databases stay valid without tiers) and part of the cache file name; `query()` searches tier 1, then each later tier whose `fallback_below` is above the best score so far, the last tier searched first in the result (the note's "after" would have been cut off by the engine's `top_k`); `query(tier=…)` searches one tier. Baselines record `retrieval_tiers` as JSON, and `compare` counts them in its same-retrieval check. `scripts/eval/eval_retrieval_dev.py --registry PATH [--agent KEY]` scores an agent's retrieval as configured. New `evals/agents/saga-fts5-no-stubs.json` (rules tier without the four 5etools bestiary stub files) for the stub question C3a left open; commands in the note. Deduplicating identical passages not built. No agent in `agents.json` uses tiers, so production is unchanged. Also: README fixes (terminal chat examples pointed lexical retrieval at all of `data/corpus/saga/`, about 59 GiB of index on the full corpus, and described it as Saga's retrieval, which is off; "`--config` for a size preset" (there is no preset flag); `--resume` growing a checkpoint for an extended vocabulary is `grimoire-train`'s only, not `grimoire-finetune`'s; BM25 in the retrieval row and diagram; British spellings). Tests: 8 in `tests/corpus/test_fts.py`, 5 in `tests/agents/test_registry.py` plus 7 validation cases, 1 in `tests/llm/test_eval_baseline.py`. Fragment `fts5-retrieval-tiers.added.md`. Next: maintainer runs the two retrieval-dev commands in the note (stubs), then C3c or D8b. |
| 2026-12-30 | `docs/setup-pages-accuracy` | none | Setup guides ([training](setup-training.md), [inference](setup-inference.md)) checked against the code and rewritten. Fixed: the terminal chat's nonexistent `--semantic` flag (it is `--encoder`, default `model`) and "required" `--vocab`; the chat app's nonexistent "Semantic retrieval" checkbox (an Embedding backend dropdown); troubleshooting that advised lowering `repetition_penalty` against repetition; resume commands without `--config` (they fell back to the default model, `total_steps` and `checkpoints/`), and resuming "for extra steps" without raising `total_steps`, which trains nothing; "checkpoints are only written at `save_every`" (the final step is always saved); `build_source_weights.py` ignoring `--stride` when `--val-split` is set; `embed_tune.py`'s `--corpus-dir` listed as required; production's fine-tune data misdescribed (it is `combined_v3_dehedged.jsonl`, 13,213 steps). Added: the `agents.json` field table, the three retrievers side by side, the presets table, the two fine-tune commands' differing defaults, what the chat app does differently from the agent (no repetition penalty; a non-lexical backend re-indexes every file of `corpus_dirs`, ignoring `corpus_include` and `retrieval`), and a Docker section. The production recipe moved to its own section, out of the general steps. Chat app fixed (fragment `chat-app-agent-settings.fixed.md`): each turn's `GenerationConfig` now starts from the loaded engine's (`_turn_gen_config`; `MultiAgentEngine.gen_config` for Auto-route), so an agent's `repetition_penalty` and loop-guard settings apply, and choosing an agent sets the loop guard checkbox from its `gen_config`; with a semantic encoder `load_agent` indexes `AgentRegistry.corpus_files()` (honoring `corpus_include`) in a directory keyed by the file set (`corpus_files_key`), and an `fts5` agent keeps its backend. Tests: `tests/ui/test_chat_agent_settings.py` (9, new), 1 in `tests/ui/test_shared_semantic_index.py`. |
| 2026-12-27 | `feat/raft-finetune-data` | D8a, C3 | [raft_data.md](raft_data.md) accepted and D8a built. `grimoire_ai/llm/data/raft.py`: twelve new field templates with two or three phrasings each (size, alignment, hit dice, speed by mode, senses, skill, damage resistances, trait, Multiattack; concentration, ritual, at higher levels), never a dev-set template (asserted at import and tested), trait sentences carrying a save DC, attack bonus, damage dice or passive Perception skipped, Perception never the skill; `open5e_qa`'s 3,205 questions kept as they are. Gold passage: the `fts5` chunk of the entity's `open5e_monsters`/`open5e_spells` entry holding the answer (by needle, or by token support for the kept rows; the same names exist in other files, e.g. Acolyte the background). Distractors: retrieved passages that don't name the entity (also without a possessive: Nystul's/Arcanist's Magic Aura) and don't contain the answer. Gold at position 1 or 2, 17% drawn as negatives with the abstention string, contexts trimmed to the 512-token window. `scripts/finetune/build_raft_data.py` writes `open5e_raft.jsonl`, `combined_v3_dehedged_d8a.jsonl` and `_d8b.jsonl` (143,374 rows each) and `d8_manifest.json`; refuses on any overlap with the dev set or the quiz (0 found) or a mix without every `open5e_qa` row. Built here: 5,844 questions, 5,634 examples (2,930 gold first, 1,854 gold second, 850 negatives, 15.1%; 205 negatives dropped because every retrieved passage named the entity, 5 without a gold chunk), contexts 385 tokens at the median and 495 at most, all 5,634 through `ConversationDataset` at 512 unchanged; two builds identical (SHA-256 of D8-A `23ed429e…`, D8-B `b7f5a96f…`). Found and fixed: the `fts5` chunker gave a sub-heading's chunk only that heading, so the 5etools "## Traits" of the Stone Giant never named it and a negative's context answered its question; chunks now lead with the heading path, the heading column keeps the nearest heading (the whole path there ranked every sub-section above the stat block: hit@5 92.9%); index version 2, dev hit@1/3/5 78.4%/93.3%/98.4% (was 76.9%/93.3%/98.4%). New `evals/agents/saga-fts5.json` (production with `fts5` over the rules files, CRAG off). Tests: `tests/llm/test_raft.py` (17, new), 2 in `tests/corpus/test_fts.py`. Commands for D8b in the note's §5. Next: D8b. |
| 2026-12-27 | `docs/raft-data-design` | D8 (note) | Design note [raft_data.md](raft_data.md). Findings in production's fine-tune mix (`combined_v3_dehedged.jsonl`, 140,945 examples; recipe read from the checkpoint's scheduler state: 13,213 steps, peak learning rate 5e-5): every example has a context, and in the forum rows (97.7% of the mix) it's another forum answer to the same question (about 68% of the mix) or a leading slice of the target's own answer (about 30%), so the model learns that a context is something to write next to or copy, not to read; the 3,205 Open5e rows (2.3%) always ask one of the same ten fields; no example ever abstains or has a context about another entity. `ConversationDataset` truncates sequences at 512 tokens from the end, so about 410 Open5e examples (12.9%, the big monsters) lose question and answer and never train; `PromptBuilder` trims the context instead. Proposed: `open5e_qa` replaced by RAFT examples built with the `fts5` retriever (gold chunk at position 1 or 2 among real distractors, same-entity chunks excluded, 17% distractor-only negatives with the abstention string, contexts pre-trimmed to the budget), new field templates with paraphrases (the dev set's ten excluded by name and by test), two candidates (D8-A: Open5e only; D8-B: also forum contexts removed), measured on the dev set in `oracle` and `retrieved` (with a new `evals/agents/saga-fts5.json` registry) and on the quiz without retrieval. The dev set decides whether D8 works, the quiz whether it ships; otherwise it becomes C3c's reader. No code changed. |
| 2026-12-27 | `chore/eval-baseline-no-retrieval` | A1 | Production's baseline as `agents.json` configures it since #237 (no corpus): `general-expansion-v1-dehedged-no-retrieval.json`, commit `07113c8` (clean), suite 2, seeds 0–9, CUDA. Sampled pass rate 20.8% (seed sd 4.2 points), token F1 0.228, greedy pass rate 26.5%; sampled wrong-answer rate 79.0%, supported-token rate 0% (no context), number/dice precision 7.3%, citation rate 10.4%; retrieval not measured. **Determinism check passed:** all 49 greedy and 490 sampled responses, and every per-item field, are identical to `-no_ctx.json` (recorded at `b4176e3` with retrieval switched off by `--context-mode no_ctx`), so the suite reproduces across runs and commits, and an agent without a corpus gets the same prompt as `no_ctx`. `compare` without a reference now resolves to this file (C3a's default-reference rule); against A1c it reproduces −8.8 points sampled (95% CI −14.1 to −4.3) and −14.3 greedy for the old Jaccard retrieval. This is the reference for every candidate from now on, and C3c's bar. No code changed. Next: D8 (RAFT data, distractors from the `fts5` backend) or C3b. |
| 2026-12-27 | `feat/fts5-retrieval-backend` | C3a, C6 | [retrieval_fts5.md](retrieval_fts5.md) accepted and C3a built. `grimoire_ai/corpus/fts.py`: `FtsCorpus` behind the engine's `query(text, top_k)` interface (excerpt = passage, source = file stem, score = `-bm25()`), chunker (blank-line paragraphs merged up to 1,200 characters, long ones cut at sentence boundaries, ATX and setext headings start a chunk, each chunk led by its heading), query of the non-stopword terms quoted and OR-ed (no FTS5 operator from user text reaches `MATCH`), heading weighted 5×, schema with the tier column for C3b, database per file set at `{corpus_dir}/.cache/fts-<hash>.sqlite`, rebuilt when a file is newer or the index version or chunk size differs, built to a temporary file and moved into place, read-only connection shared across threads behind a lock. `agents.json`: optional `"retrieval": {"backend": "fts5"}` (default `lexical`, validated; unknown settings refused), used by `build_engine` and `build_router`; recorded as `agent.retrieval_backend` and `corpus.backend` in baselines and part of `compare`'s same-retrieval check. Saga unchanged (no corpus), so production is untouched. `scripts/eval/eval_retrieval_dev.py` and `grimoire_ai/llm/eval/retrieval_dev.py`: offline hit@k, latency and top-1 score quantiles on the dev set, no model. On Saga's 70 rules files: hit@1/3/5 76.9%/93.3%/98.4%, 2.3 ms per query (Jaccard 0.0%/0.0%/0.4%, from the note). Found: most top-1 misses are the right entity's 5etools stub (name, size, type, CR, no stat block, often duplicated across two bestiary files), which BM25's length normalization ranks above the full Open5e entry; C3b measures deduplication or dropping the stubs. Top-1 scores don't separate hits from misses but do separate answerable (median 18.6) from unanswerable questions (8.8), the input for C3c's and C7's thresholds. Also the promised `compare` fix: the default reference is now the baseline of production's checkpoint measured on the candidate's quiz, in its context mode, with the agent settings `agents.json` has now (settings added later count as their default), so the five baselines sharing production's checkpoint no longer make it ambiguous; until production's no-retrieval baseline exists, `compare` without a reference says so and lists the others. Tests: `tests/corpus/test_fts.py` (18, new), `tests/llm/test_retrieval_dev.py` (3, new), 6 in `test_registry.py`, 2 plus an extended CLI test in `test_eval_baseline.py`; same 45 Windows temp-file failures as `main`. Fragment `fts5-retrieval-backend.added.md`. Next: production's no-retrieval baseline, then D8 or C3b. |
| 2026-12-27 | `fix/saga-no-retrieval` | C3, A1 | Saga's retrieval switched off: `corpus_dirs` and `corpus_include` removed from its `agents.json` entry. Measured in `chore/eval-baselines-a1c-a8c`: the same suite with `--context-mode no_ctx` (equivalent to no corpus: the same prompt) against production, sampled pass rate 20.8% against 12.0% (−8.8 points for retrieval, 95% CI −14.3 to −4.1), greedy 26.5% against 12.2% (−14.3, −24.5 to −6.1), both Holm-significant; wrong-answer rate 79.0% against 88.0%. Code: an agent without a corpus gets `runs.retrieval = None` (it used to produce an empty item list, which `compare` refused as differing items); `compare` then leaves `retrieval.hit_rate` out with a note, and the quiz metrics decide; the run summary prints "not measured". Counting every query as a miss would have read as a retrieval regression. README, architecture and setup guide say Saga runs without retrieval; the unreleased fragment from #234 replaced by `saga-no-retrieval.changed.md`, the net change since 3.1.0. Tests: 2 new in `test_eval_baseline.py`; Saga built from `agents.json` answers with an empty context. Next: production's baseline of this configuration (also a determinism check: its greedy answers must equal the no-context file's), then C3a. C3c's bar is the no-retrieval baseline. |
| 2026-12-27 | `chore/eval-baselines-a1c-a8c` | A1c, A8c | Production's first baselines, all at commit `294d40d` (clean), suite 2, Saga's 70-file corpus, CUDA. **A1c** (`general-expansion-v1-dehedged.json`, quiz, seeds 0–9): sampled pass rate 12.0% (seed sd 4.2 points, per seed 6.1–18.4%), token F1 0.217, greedy pass rate 12.2%, retrieval hit rate 15%; sampled wrong-answer rate 88.0%, supported-token rate 34.2%, number/dice precision 42.7%, citation rate 11.8%, no abstentions; 22% of quiz questions got no context (CRAG or the threshold dropped everything). **Retrieval as shipped hurts on the quiz** (`general-expansion-v1-dehedged-no_ctx.json`, the same suite with `--context-mode no_ctx`, seeds 0–9, recorded at this branch's commit `b4176e3`, whose runtime code is `294d40d`'s): sampled pass rate 20.8% without context against 12.0% with it, paired −8.8 points (95% CI −14.3 to −4.1); greedy 26.5% against 12.2%, −14.3 (−24.5 to −6.1); both survive Holm. Wrong-answer rate 79.0% against 88.0%; citation rate no difference. Retrieval makes the model copy (supported-token rate 0% → 34%), but what it copies is mostly irrelevant (offline hit@5 0.4%), so it pulls answers away from what the weights get right. This also explains the earlier 21.6% against 12.0%. Any new retrieval (C3c) must beat the no-context baseline, not only production's. **A8c** (dev set, seeds 0–4), sampled pass rate: `no_ctx` 5.3%, `retrieved` 7.3%, `oracle` 5.5%. Paired: retrieved vs no_ctx +1.9 points (95% CI +0.5 to +3.5), oracle vs retrieved −1.7 (−3.7 to +0.1), a tie. Supported-token rate 0% / 50% / 56%, number precision 1.5% / 51% / 73%, citation rate 10.8% / 8.9% / 1.6% (oracle vs retrieved −7.3 points, −9.1 to −5.6). 0 of 45 unanswerable items abstained in any mode. Reading the oracle responses: the model answers in one of its five fine-tune templates whatever the question asks ("Which conditions is a Steam Mephit immune to?" → "A Steam Mephit has an armor class of 10."), copying a real field from the passage, the wrong one; so number precision rises while answers stay wrong, and the grounding metrics measure copying, not correctness. **Decision per the plan's rule:** the reader is the bottleneck (oracle no better than retrieved), and retrieval fails as well (offline hit@5 0.4%); D8 first, with C3a before it as a cheap prerequisite for realistic distractors; D8 keeps the dev set's templates out of training. Files: 3.4 MB together (dev-set files 0.8–1.4 MB, above the note's 0.5 MB estimate because they store contexts for 300 items × 6 responses). Known snag: five baselines now share production's checkpoint, so `compare` without a reference refuses as ambiguous; name the reference until that's fixed. |
| 2026-12-27 | `docs/fts5-retrieval-design` | C3, C6 (note) | Design note [retrieval_fts5.md](retrieval_fts5.md) merging C3 and C6. Findings in the current lexical retrieval: the Jaccard score of a 4-gram against a q-stem question is at most 4/q (0.44 for the 9-stem grappling question), so CRAG's 0.7 "Correct" threshold is unreachable for questions over five stems and the corrective retry fires on nearly every query; stopwords count as overlap; a 4-gram in several files keeps the first file only; 200-character windows usually lack their subject; possessives stem to `creature'` and never match. Offline probe on the dev set's 255 answerable items over Saga's 70 files, hit = entity name and every keyword in the top-k context: Jaccard hit@1/3/5 0.0%/0.0%/0.4% at 116 ms per query; an FTS5 + BM25 prototype (1,200-character paragraph chunks led by their heading, heading weighted 5×) 77.6%/93.7%/97.3% at 2 ms. Whole corpus in FTS5: 526 MiB in 498,819 chunks, 29 s, 860 MiB on disk, 54 ms worst-case query, flat memory; no new dependency. Proposed: `FtsCorpus` behind the existing `query()` interface, opt-in via `retrieval.backend`; tiers (rules always, RPG Stack Exchange as a measured fallback, Gutenberg/wiki/books never); raw BM25 with thresholds fitted on the dev set. No code changed. |
| 2026-12-27 | `fix/saga-retrieval-corpus` | C3 (stopgap), A1c, A8c | Found while estimating A1c's run time: `agents.json` gave Saga all of `data/corpus/saga/` (1,669 files, 538 MiB, mostly pretraining text: 603 Gutenberg books, 217 RPG Stack Exchange dumps, the Forgotten Realms wiki), and no lexical cache existed. Measured on a 40-file sample: about 112 bytes of RAM per byte of text, so about 59 GiB for the full index on a 15.7 GB machine. The baseline suite and chat could not have built Saga's retrieval. New optional `corpus_include` in `agents.json` (file-name patterns, case-insensitive, validated at load); Saga's set to `srd_*`, `open5e_*`, `5etools_*`, `dnd_*`, `encounter_*`, `dice_*`: 70 files, 5.4 MiB, built in 3 s at 0.23 GiB, 72 MiB cache, about 150 ms per query. Fixed on the way: the lexical cache was one `lexical.pkl` per directory with an mtime-only freshness check, so a narrowed file set would have loaded the wider set's stale index; now one `lexical-<hash>.pkl` per file set. Baseline files record `corpus.include`, and `compare` treats a different include list as a retrieval change. Not measured against before: the previous configuration couldn't be built here, so A1c is production's first baseline on this corpus. Spotted for A8c: "passive Perception of an Aboleth" retrieves a 5etools spells file as top-1 (Jaccard, C6). Tests: 6 in `tests/agents/test_registry.py`. Fragments `corpus-include.added.md`, `saga-retrieval-corpus.changed.md`. Next: A1c and A8c runs. |
| 2026-12-27 | `feat/hallucination-dev-set` | A8b | Dev set and context modes, [hallucination_metrics.md](hallucination_metrics.md) §8 (proposed). Found: production's fine-tune (`combined_v2`) contains all 3,205 `open5e_qa` rows, so the plan's held-out stopgap doesn't exist. Instead `grimoire_ai/llm/eval/devset.py` and `scripts/eval/build_dev_set.py` ask about fields the fine-tune's templates never asked about (passive Perception, ability scores, attack bonus, save DC, languages, immunities; spell components, saving throw, damage), 255 items over 10 templates from the 641 passages, each with the answering span as gold context (max 1,368 characters, so the 512-token budget doesn't trim it), plus 45 unanswerable questions about invented names (2 of 135 candidates found in the corpus and dropped). 0 overlaps with 2.08M fine-tune questions and the quiz; rebuilding gives the same SHA-256. Committed as `evals/dev/open5e_dev.jsonl` with the SRD 5.1 CC-BY-4.0 attribution in `evals/dev/README.md`. `InferenceEngine.respond(context_override=...)`, `eval_quiz`/`run_suite(context_mode=...)`, `baseline.py run --context-mode {retrieved,no_ctx,oracle}`, recorded as `suite.context_mode`; `compare` across modes notes it and never ships. Unanswerable items pass only by abstaining (keyword recall of an empty list is 1.0). Fixed while testing: saving throws are lowercase in spell text (15 candidates before, 105 after); a long paragraph was cut from its start and lost the answer, now cut around it. Tests: `tests/llm/test_devset.py` (new, incl. the committed file), additions to `test_eval_baseline.py`, `test_engine.py`. Fragment `hallucination-dev-set.added.md`. Next: A8c, the three runs (commands in `scripts/eval/baseline.py`'s docstring). |
| 2026-12-27 | `feat/hallucination-metrics` | A8 (note), A8a | Design note [hallucination_metrics.md](hallucination_metrics.md), decisions in §7 accepted as proposed, and its first PR. `grimoire_ai/llm/eval/grounding.py`: supported-token rate (numbers, dice, stemmed non-stopwords and acronyms not in the question, found in the injected context), number/dice precision (context or gold answer), fabricated citations (page references and "(emphasis mine)" not in the context), abstention, the four-way outcome with `answerable` items, aggregates with a length breakdown (≤16, 17–32, >32 words). `PromptBuilder.context_ids` and `InferenceEngine.last_context` record the context the prompt carried after the budget trim, not the untrimmed excerpts; `eval_quiz` stores it. Suite version 2: per-item context and grounding fields, `aggregate.grounding` per quiz run; `compare` adds wrong-answer rate, supported-token rate, number precision and citation rate per quiz run as non-primary rows. Found while scoring production's last five stored quiz runs (245 responses, no corpus): 12.7% carry a page citation, number/dice precision against the gold answer is 7.3%, 226 of 245 answers are over 32 words, and every response that opened with "I don't know" or similar was a forum opener followed by an answer, so the abstention rule also requires at most 25 words, no number, and no "if"/"whether" after the phrase. Tests: `tests/llm/test_grounding.py` (new), additions to `test_eval_baseline.py`, `test_engine.py`, `test_prompt.py`. Fragment `hallucination-metrics.added.md`. Next: A8b, or A1c (production's baseline, now with grounding fields). |
| 2026-12-25 | `docs/hallucination-methods` | C1e, C8, C9, C10, D10 | Six common hallucination-reduction methods assessed against Grimoire's architecture, [hallucination_plan.md](hallucination_plan.md) Part 7. RAG and narrow fine-tuning were already the plan. Added: C8 quote-first answers with copy-constrained decoding (structured output instead of prompt instructions, which a 25M model without a system prompt can't follow), C9 abstention on low content-token confidence with a fitted threshold, C10 per-sentence verify-and-trim with A8's scorer, self-consistency across C1e's samples, D10 hallucination reports from the chat UI as dev and fine-tune data. Not taken: prompt-only context locking, schemas for free-form answers, judge ensembles before A3, escalation to a larger model (local only), human review at answer time. An entailment model stays a later, optional step after C10. Order table updated. The plan's first-person passages rewritten in a neutral voice, since it's now published on the docs site. |
| 2026-12-25 | `ci/docs-site` | E7 | Documentation site with Zensical, following `first-order-engine`. `mkdocs.yml` (Material theme, nav over every page in `docs/` including `history/`, mkdocstrings for seven API reference pages: agent registry, inference engine, conversation state, model, tokenizer, lexical corpus, eval baseline), `docs/index.md` and `docs/changelog.md` as snippets of the README and changelog, `.github/workflows/docs.yml`, `docs` extra in `pyproject.toml`, `site/` ignored. Found while building: `--strict` doesn't check links inside snippets, links to files outside `docs/`, or absolute site links, so `tools/check_site_links.py` checks the built HTML (pages, files and anchors; tested against planted broken links). Fixed for it: README links now absolute (site pages, or GitHub for files outside `docs/`), as in `first-order-engine`; 23 source links in `history/` now pinned to the commit each document was last revised at, since their line numbers had drifted; one anchor that differs between GitHub and Zensical (CUDA heading renamed). `tools/check_docstrings.py` adapted; its 10 warnings fixed (indentation, three missing annotations, a return annotation on `AgentRegistry.build_engine`). American English in all docs and docstrings: 85 files, prose and docstrings only, code spans and identifiers untouched. Tests: same 45 Windows temp-file failures as `main`, no new ones. |
| 2026-12-25 | `docs/hallucination-plan` | Docs | README rewritten (422 to 222 lines). Fixed: retrieval described as semantic-first while Saga built from `agents.json` is lexical; a `--semantic` CLI flag that doesn't exist (`--encoder`); a Python API example that embedded a file path instead of its text; "tests all green"; the `docs/` description. Added: current state and limitations, a quickstart (install, preprocess step that was missing, train, fine-tune, chat), the release and PR workflow, the pinned eval suite, kNN-LM, links to the roadmap and plans. The 36-row component table, presets, transformer and training details and technical references moved to the new [architecture.md](architecture.md), with a "Retrieval today" section, rows for the eval suite and kNN-LM, and references for MLA, RETRO, CRAG and kNN-LM. |
| 2026-12-25 | `docs/hallucination-plan` | A3, A8, B1e, C1f, C6, C7, D8, D9 | Plan for cutting hallucinations in Saga, [hallucination_plan.md](hallucination_plan.md): separates retrieval misses, reader failures and missing abstention; hallucination metrics and an oracle-context diagnostic first, then decoding and abstention, retrieval (BM25, hybrid, reranker, chunking), RAFT-style fine-tune data, citation stripping; pretraining last. Part 6 compares USTM-1 (155K parameters, 900M tokens, on a Casio calculator) with `small-25M` and records what was taken (length breakdown in A8, an extra decoding row, D9 as a validator, C1f restart conditions, WSD split, Muon ahead of B1d, the embedding table's share of parameters) and what wasn't (its calculator-specific architecture, MXFP4 QAT, LLM-generated fine-tune data, its eval method). New items A8, C6, C7, D8, D9 added as open; no code changed. |
| 2026-12-19 | `feat/eval-baseline-runner` | A1a, A2 (synthetic) | Implemented [eval_baseline.md](eval_baseline.md) §3, §4, §6, §7. `grimoire_ai/llm/eval/baseline.py`: suite runner on the agent as `agents.json` builds it (greedy quiz, sampled quiz over seeds, retrieval; held-out loss left `None` for A1b), baseline document (checkpoint hash, step, config and provenance, agent settings, corpus manifest, git commit and dirty flag, environment; repository-relative paths), item keys, paired bootstrap, exact McNemar, Holm, `compare` with verdicts and ship rule, markdown table. `scripts/eval/baseline.py run` / `compare`: refuses a dirty tree without `--allow-dirty`, an agent whose corpus did not load, an existing file without `--overwrite`, and an ambiguous default reference (production and its A/A re-run share a checkpoint). `AgentRegistry.build_engine(checkpoint=...)` and `corpus_files()`. `eval_quiz` seeds question i with `s * 1_000_003 + i` (was `s + i`, overlapping across seeds). Tests `tests/llm/test_eval_baseline.py` (25): synthetic procedure check over 400 null comparisons of 49 items, interval coverage 97.3%, McNemar rejection 1.8% (both conservative; discrete data, exact test); 97.5% power at +35 points. Smoke run of `run` and `compare` end to end on a tiny random model with the real tokenizer. Fragments `eval-baseline-suite.added.md`, `quiz-seed-streams.changed.md`. Next: A1b. |
| 2026-12-19 | `docs/eval-baseline-design` | A1 (note), A2 | Design note for the pinned eval suite and baseline file, [eval_baseline.md](eval_baseline.md). Findings in the current harness: perplexity is computed on the tail of `corpus.bin`, which `--val-stratified` checkpoints trained on, and `corpus.bin` was rebuilt after production's pretrain while checkpoints record no training corpus, so no held-out split exists for production; the quiz ran without a corpus (the bare model, not the agent); sampled runs' seed streams overlap (`seed + i`); under production's lexical retrieval the hit rate cannot change between checkpoints; with 49 questions a paired pass-rate test resolves about 18 points. Proposed: measure the agent as built from `agents.json`; greedy plus 10-seed sampled quiz; held-out documents excluded from future corpora, with checkpoint provenance; committed baseline files keyed by item; paired bootstrap and exact McNemar; Holm-corrected wins, unadjusted regressions; A2 recast as the procedure check. Decisions in §9 accepted as proposed. |
| 2026-12-19 | `chore/repo-cleanup` | E3, workflow | Repository cleanup. Eight superseded plan and log documents moved to `docs/history/`, the eight eval and comparison outputs from the root to `docs/history/eval-outputs/`; 130 references in 54 files (docs, docstrings, tests) rewritten, every relative Markdown link checked. `CLAUDE.md` removed. Dead code: `scripts/scrape/scrape_dandwiki.py` (nothing in the corpus came from it, homebrew content against ground rule 8, needed two undeclared packages) and `scripts/scrape/scrape_arxiv.py` (output never entered the corpus) removed, README and `scripts/README.md` updated. A scan of `grimoire_ai/` found no unreferenced modules or public names beyond UI callbacks wired in their own files and entry points; the other scrapers without references produced corpus files still in use and stay. Workflow: branches are created with the change. Local only (untracked): checkpoints pruned to production's fine-tune and the final steps of the `general_expansion_v1` and `_v3` pretrains (18 intermediate steps and 9 embedding adapters trained on deleted bases removed, 6.3 GB to 874 MB). |
| 2026-12-19 | `release/3.1.0` | E6, Release | Version 3.1.0: twelve fragments written from #204–#224 and the direct commits since v3.0, built into `CHANGELOG.md` with a summary; `__version__` 3.1.0. New production checkpoint `general-expansion-v1-dehedged` (via `general-expansion-v1`), templated loop-guard fix and Saga's loop-guard config, kNN-LM decoding (experimental), dehedge, sourcebook-rename and EntiGraph-timeout scripts, scripts moved by pipeline stage, fine-tune checkpoint pruning by default, three fixes (version number, vocabulary resize on GPU, Windows console encoding). Found while writing them: #222 had moved five public names out of `embed_tune` without re-exporting them, which would have made this a major release; re-exported, with a test. A minor release: every 3.0 checkpoint and `agents.json` still loads. After merging: tag `v3.1.0`, GitHub release from the section. Next: A1. |
| 2026-12-19 | `ci/changelog` | E2 | Changelog fragments and PR checks. `changes/README.md` (kinds `breaking`, `removed`, `model`, `changed`, `deprecated`, `added`, `fixed`; `model` for a new production checkpoint with its measured deltas), `tools/changelog.py` (`check`, `check --base --title`, `build <version>`; `build` sets `__version__` and refuses a version not above the current one), `CHANGELOG.md` with an Unreleased heading and pointers to the 1.0–3.0 releases, `.github/workflows/pull-request.yml` (conventional title, fragment unless the type needs none). `tests/test_changelog.py` (27 tests). New item E6: release 3.1.0 with backfilled fragments. Next: E6. |
| 2026-12-19 | `build/version-source` | E1 | One version source: `grimoire_ai.__version__` = `3.0.0` (was `0.1.0` in two places, against the v3.0 release); `pyproject.toml` reads it via `[tool.setuptools.dynamic]`. Build metadata checked: `Version: 3.0.0`. `tests/test_version.py` (3 tests): `X.Y.Z` form, no static version in `pyproject.toml`, `__version__` assigned in one file only. Tags `vMAJOR.MINOR.PATCH` from the next release (v3.1.0); existing tags left as they are. Next: E2. |
| 2026-12-19 | `docs/roadmap` | All | Roadmap created from PLAN.md, the topic plans, expansion_PLAN.md, training_PLAN.md, known_bugs.md and SESSION_HANDOFF.md. Parts A (measurement), B (model), C (retrieval), D (data), E (releases); ground rules, evaluation contract, order. Statuses as found: C1a–C1b done, C1c code done (#217) with the go/no-go run open, C2 done (already wired in the chat loader), D1 pretrain rebuilt with fine-tune and comparison open. Next: E1, E2. |
