# Changelog

Grimoire's releases, newest first. Versions follow `MAJOR.MINOR.PATCH`; what makes a release major
is set out in the roadmap (`docs/roadmap.md`, item E1).

## Unreleased

Changes waiting for the next release are fragments in `changes/` (see `changes/README.md`).

## 3.1.0 (2026-12-19)

A minor release: a new production checkpoint for Saga, a fix for repetition loops with changing
values, experimental kNN-LM decoding, and fine-tune data tooling. Scripts moved into per-stage
folders, and fine-tuning now keeps only its last 3 checkpoints by default: see Changed. Every
checkpoint and `agents.json` from 3.0 still loads.

### New production checkpoint: saga now runs general-expansion-v1-dehedged

`agents.json`'s `saga.checkpoint` is now
`checkpoints/finetune/general-expansion-v1-dehedged/step_0013213.pt`, replacing
`saga-se-qa-weighted-clean-v2`. It was reached in two steps:

- `general-expansion-v1` (2026-08-19): a pretrain on the general-content corpus expansion (324M
  tokens) and a full fine-tune on 140,945 examples. Quiz (5 seeds) tied with the previous
  checkpoint: pass rate 16.3% vs 15.1%, keyword recall 10.7% vs 9.3%, token F1 0.175 vs 0.174, all
  inside the seed-to-seed spread. Shipped for its general conversation; it largely removed the
  forum-answer voice seen after pretraining.
- `general-expansion-v1-dehedged` (2026-08-24): the same pretrain, fine-tuned on data with
  forum-style openers removed from 0.6% of the general Q&A examples. Quiz tied with
  `general-expansion-v1` (pass rate 21.6% vs 22.9%, keyword recall 13.7% vs 13.7%, token F1 0.223
  vs 0.229, within the seed spread), fewer forum-voice phrases in a 5-seed qualitative pass
  (about 7–8 per 60 completions vs 12 or more), lower perplexity on the shared pretrain corpus
  (88.7 vs 99.7).

The two pairs of quiz numbers come from different eval settings and are not comparable with each
other. A residual forum voice remains (`docs/known_bugs.md`). Checkpoints are not in the
repository: train them as described in `docs/history/training_PLAN.md`.

### Changed: fine-tuning keeps only the last 3 checkpoints

`grimoire-finetune` and `scripts/train/finetune_saga.py` now delete older `step_*.pt` files and
keep the 3 most recent (new flag `--keep-last-n-checkpoints`, default 3). The final checkpoint is
always kept. With the 100-step `--save-every` default, one fine-tune run had left 133 checkpoints
(about 38 GB). Pass `--keep-last-n-checkpoints 0` to keep every checkpoint as before. Pretraining
is unchanged. In Python, `Trainer(keep_last_n_checkpoints=N)`; the default `None` keeps all.

### Changed: saga's repetition-loop guard catches templated loops

`agents.json`'s `saga.gen_config` sets `loop_guard_max_period` to 16 (was 4) and
`loop_guard_template_match_ratio` to 0.6, so Saga's answers stop repeating sentence templates
whose numbers or names change from one repeat to the next. Checked against the original bug
report with no regression on the quiz. Agents with their own `gen_config` are unaffected.

### Changed: scripts and repository files moved

`scripts/` is grouped by pipeline stage: `scrape/`, `corpus/`, `finetune/` (with `data/`),
`retrieval/`, `train/`, `eval/` (with `data/`), `export/` and `references/`; `scripts/README.md`
lists them. Commands that call a script by its old path need the new one, e.g.
`python scripts/eval/evaluate.py` and `python scripts/train/finetune_saga.py`. The quiz file is now
`scripts/eval/data/saga_quiz.jsonl`.

In the repository root, the `train_config_*.json` files moved to `configs/`, the Windows launchers
(`Grimoire-*.bat`) to `windows/` and the icon to `assets/`.

### Added: script to remove forum-style openers from fine-tune data

`scripts/finetune/dehedge_finetune_data.py --input X.jsonl --output Y.jsonl` removes leading
meta-commentary from assistant answers ("I would say that…", "As you can see in this answer…",
"To be honest…") and leaves real expressions of uncertainty ("I'm not sure whether…") alone. It
only acts at the start of an answer, and skips an example when the rest would be under 20
characters or would start with punctuation. `--dry-run` reports counts without writing,
`--show-examples N` prints before/after pairs. Used to build the current production checkpoint;
applying it to the D&D Q&A sets lowered quiz scores, so it is meant for general-content data.

### Added: timeout option for EntiGraph generation

`scripts/finetune/generate_open5e_entigraph.py --timeout SECONDS` sets the Open5e API request
timeout (default 30, as before). The API regularly took longer than 30 seconds on the monsters and
conditions endpoints during large runs.

### Added: scoped kNN-LM decoding (experimental)

An opt-in decoding mode that mixes the model's next-token distribution with one built from the
passages retrieved for the current question, pulling answers towards tokens that appear in their
context.

- `grimoire_ai.llm.inference.knn_lm`: the per-query store, the kNN distribution and a learned gate
  that sets the mixing weight per position.
- `InferenceEngine(knn_lm=...)`: applies it at every decoding step. With no retrieved context it
  does nothing; with the weight at 0 the output equals plain generation.
- `scripts/eval/fit_knn_gate.py`: fits the gate on question–answer records the model was not
  fine-tuned on (`--exclude` drops overlaps; the quiz is always excluded) and reports held-out NLL
  with and without kNN.

Not yet shown to improve answers: the go/no-go fit and the quiz ablation are still to run
(`docs/KNN_LM.md`). Off unless `knn_lm` is passed.

### Added: script to tag official sourcebooks for sample weighting

`scripts/scrape/rename_wotc_sourcebooks.py` renames official D&D sourcebook and adventure files
(87 in the Saga corpus) to `wotc_book_*.txt`, so a `--weight-pattern` entry can weight them. They
had no common filename prefix and fell through to the catch-all weight. Safe to run twice.

### Fixed: repetition-loop guard missed loops with changing values

`RepetitionLoopGuard` only stopped exact repeats, so a loop such as the same stat-block sentence
with a different value each time ran on to the token limit. New option
`loop_guard_template_match_ratio` (in `GenerationConfig`, `agents.json`'s `gen_config`,
`--loop-guard-template-match-ratio` on `grimoire-chat` and `scripts/train/compare_checkpoints.py`,
`--quiz-loop-guard-template-match-ratio` on `scripts/eval/evaluate.py`): below 1.0, a cycle counts
as a repeat when that share of its positions recur, and only the recurring positions are blocked.
The default 1.0 behaves as before.

### Fixed: reported version was 0.1.0

`grimoire_ai.__version__` and the installed package metadata said 0.1.0 while the releases were
at 3.0. The version is now set in one place and matches the release. Re-run `pip install -e .` in
an existing environment to refresh the installed metadata.

### Fixed: vocabulary resize failed for checkpoints on the GPU

`resize_checkpoint_vocab` and `resize_optimizer_vocab_state` created the new rows on the CPU, so
growing the vocabulary of a checkpoint or optimizer state loaded on CUDA failed with a device
mismatch. The new rows now go on the same device as the existing ones.

### Fixed: corpus build crashed on Windows when output was redirected

`scripts/corpus/build_saga_corpus.py` printed progress lines with non-ASCII characters, which
raised `UnicodeEncodeError` on Windows when its output was piped or redirected to a file. Output is
now written as UTF-8.

## 3.0 (2026-08-17)

Model architecture options (Multi-Head Latent Attention, Multi-Token Prediction, RETRO-style
chunked cross-attention), cross-encoder reranking, corrective retrieval (CRAG), grammar-constrained
decoding, a reworked quiz scorer, corpus curation and synthesis tools, and separate training and
chat apps. Full notes: the [v3.0 release](https://github.com/BasLinders/grimoire/releases/tag/v3.0).

## 2.0 (2026-06-13)

Full notes: the [v2.0 release](https://github.com/BasLinders/grimoire/releases/tag/v2.0).

## 1.0 (2026-06-07)

First release. Full notes: the [V1.0 release](https://github.com/BasLinders/grimoire/releases/tag/V1.0).
