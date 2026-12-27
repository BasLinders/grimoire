# Pinned eval suite and baseline file (A1)

Design note for roadmap item A1. Status: **accepted** (2026-12-19), all decisions in §9 as
proposed. Implementation follows in the PRs listed in §8.

## 1. Goal

Ground rule 1 says a change that can alter model output ships only with a clear win on one metric
and no regression on the others, measured against production. Today that rule cannot be applied:

- A comparison is a set of loose numbers read by eye. Nothing records which checkpoint, seeds,
  decoding settings, corpus or code produced them.
- The statistics do not separate a real difference from noise.

A1 makes a comparison a pair of committed files and one command: each checkpoint gets a baseline
file that fully describes how it was measured, and `compare` gives a paired verdict per metric
with an interval.

## 2. What the current harness measures, and what is wrong with it

Read from `grimoire_ai/llm/eval/` and `scripts/eval/evaluate.py` on 2026-12-19.

| Metric | How | Problem |
|---|---|---|
| Perplexity / BPC | First 50 batches of the last `val_split` slice of `corpus.bin` | **Not held out.** Checkpoints trained with `--val-stratified` hold out scattered blocks, not the tail. And `corpus.bin` was rebuilt on 2026-08-22 for the v3 run, after production's pretrain (2026-08-17): the split production held out cannot be reconstructed, because checkpoints do not record their training corpus. |
| Retrieval hit rate | 20 keyword queries, hit when the top-1 passage holds every keyword | With `--corpus-limit 200` both checkpoints scored 0/20 (the answering files were not sampled). Under production's lexical retrieval the result does not depend on the checkpoint at all. |
| Quiz | 49 questions, greedy, 128 tokens; pass = keyword recall ≥ 0.5; token F1 | Runs **without a corpus** unless one is passed (the stored reports say "No corpus attached"), so it measures the bare model, not the agent users talk to. Sampled runs seed question *i* with `seed + i`, so the streams of runs with seeds 0–4 overlap. |
| Reports | `data/eval/eval_<timestamp>.json`, gitignored | No checkpoint, seeds, settings, corpus or commit recorded. They do keep per-question results, which is what makes paired comparison possible. |

Item resolution: the quiz has 49 questions. If 20% of them flip between two checkpoints, a paired
test with 80% power at the 5% level detects a pass-rate difference of about 18 points
(n ≈ 7.85 · 0.2 / δ²). The sampled mode in §4 has more resolution than one greedy pass; A3 grows
the quiz.

## 3. What is measured: the agent, as it ships

The suite evaluates an **agent configuration**, not a bare checkpoint: the engine is built by
`AgentRegistry.build_engine` from `agents.json` (corpus directories, CRAG, corrective retry,
generation config), with the checkpoint swapped in for candidates (`build_engine` gains a
`checkpoint` override in A1a). A comparison then answers the
question that matters: does Saga get better if this checkpoint (or retrieval change, or decoding
change) ships?

Consequences:

- Quiz answers are grounded by retrieval, as in chat. Quiz numbers from before A1 are not
  comparable with A1's, and the note says so wherever they meet.
- Under production's lexical retrieval, the retrieval hit rate is identical across checkpoints.
  It is still recorded (a retrieval change moves it), and `compare` marks it "unchanged by
  construction" when both files share retrieval settings and corpus.
- The full lexical index must fit in memory (C3). If it does not, the run stops with a message;
  it never silently samples the corpus. `--corpus-limit` stays a development flag, never used for
  a baseline.

## 4. The suite (version 1)

Version 2 (A8a) adds the injected context and the grounding metrics to every quiz item; see
[hallucination_metrics.md](hallucination_metrics.md).

| Run | Settings | Output per item |
|---|---|---|
| `quiz_greedy` | Greedy, 128 new tokens, otherwise the agent's `gen_config` (repetition penalty, loop guard) | response, pass, keyword recall, token F1 |
| `quiz_sampled` | The agent's `gen_config` exactly, 10 seeds (0–9) | the same, per seed |
| `retrieval` | `SAGA_QUERIES`, top-1, `corpus.query` on the agent's corpus (CRAG acts on the quiz's retrieval, not on this hit rate) | hit, top source |
| `heldout_loss` | Loss and BPC on the held-out documents (§5) | per document: tokens, loss |

**Seeds.** Question *i* under run seed *s* uses `torch.manual_seed(s * 1_000_003 + i)`, so no two
(seed, question) pairs share a stream. Candidate and production use the same seed list.

**Item identity.** Each quiz item and query is keyed by the first 12 hex digits of the SHA-256 of
its text. `compare` aligns items by key and refuses to compare two files whose item sets or suite
versions differ.

**Suite version.** The suite (quiz file, query set, held-out list, decoding rules, scoring code) has
a version, `1` here. Any change to it bumps the version; baselines of different versions are not
compared.

## 5. Held-out perplexity

The only way to get a held-out language-model number that survives corpus rebuilds is a held-out
set defined by **documents**, not by offsets in `corpus.bin`.

- `evals/heldout_docs.txt`: a seeded sample of corpus files, stratified by weight tier (the
  `--weight-pattern` tags), about 1% of each tier's tokens and at least 3 files per tier. Committed,
  with its SHA-256 recorded in each baseline.
- Preprocessing gets `--exclude-list evals/heldout_docs.txt`; from then on no `corpus.bin` contains
  those documents.
- Perplexity is computed by tokenizing the held-out files directly (windows of `max_seq_len`,
  stride `max_seq_len`), independent of any `corpus.bin`. It is reported overall and per tier.
- **Checkpoint provenance.** Training writes a `provenance` entry into every checkpoint: the git
  commit, the training config, the SHA-256 of the corpus document manifest, the exclusion list's
  SHA-256 and, for a fine-tune, the parent checkpoint's SHA-256. A baseline reports
  `heldout_loss.contamination` as `held_out` only when the checkpoint's lineage excluded the
  current list, `trained_on` when it is known not to, and `unknown` for checkpoints without
  provenance.

Every checkpoint on disk today is `unknown` (in practice: trained on). For them the held-out loss
is recorded but is **not a gate metric**; it becomes one for the first pretrain run after the
exclusion lands.

## 6. Baseline file

`evals/baselines/<name>.json`, committed. About 0.5 MB with all responses; responses are kept so
the qualitative metrics (A5) can be computed later from the same runs.

```json
{
  "schema_version": 1,
  "name": "general-expansion-v1-dehedged",
  "created": "2026-12-20",
  "suite": {
    "version": 1,
    "quiz": {"path": "scripts/eval/data/saga_quiz.jsonl", "sha256": "…", "items": 49},
    "queries_sha256": "…",
    "heldout_list_sha256": "…",
    "seeds": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
  },
  "checkpoint": {"path": "…", "sha256": "…", "step": 13213, "config": {}, "provenance": null},
  "agent": {"name": "saga", "agents_json_sha256": "…", "gen_config": {}, "crag": true, "corrective_retry": true},
  "corpus": {"dirs": ["data/corpus/saga/"], "files": 1469, "manifest_sha256": "…"},
  "code": {"git_commit": "…", "dirty": false, "grimoire_version": "3.1.0"},
  "environment": {"device": "cuda", "torch": "…", "python": "…"},
  "runs": {
    "quiz_greedy":  {"aggregate": {}, "items": [{"id": "…", "pass": true, "keyword_recall": 0.5, "token_f1": 0.21, "response": "…"}]},
    "quiz_sampled": {"aggregate": {}, "items": [{"id": "…", "pass": [true, false], "keyword_recall": [], "token_f1": [], "responses": []}]},
    "retrieval":    {"aggregate": {"hit_rate": 0.0}, "items": [{"id": "…", "hit": false, "top_source": "…"}]},
    "heldout_loss": {"loss": 0.0, "bpc": 0.0, "tokens": 0, "per_tier": {}, "contamination": "unknown"}
  }
}
```

A run refuses to write a baseline from a dirty working tree unless `--allow-dirty` is passed, and
records `dirty: true` when it is. Production's baseline is found by matching the checkpoint
SHA-256 that `agents.json` points at, so there is no separate pointer to keep up to date.

## 7. Comparison and statistics

`compare <candidate> [<reference>]` aligns items by key and reports, per metric, the paired difference, its 95% interval and a verdict.

Without a reference, `compare` takes the baseline of production's checkpoint that was measured on
the candidate's quiz, in its context mode, with the agent settings `agents.json` has now
(currently `general-expansion-v1-dehedged-no-retrieval.json`). Other baselines of the same
checkpoint, such as older settings or diagnostic modes, are only used when named.

| Metric | Paired statistic |
|---|---|
| Greedy pass rate | Difference in pass rate; exact McNemar test on the discordant items (b, c), reported with b and c; interval by paired bootstrap |
| Greedy keyword recall, token F1 | Mean of per-item differences; paired bootstrap interval |
| Sampled pass rate, keyword recall, token F1 | Per item, the mean over the 10 seeds; then the mean of per-item differences, paired bootstrap interval over items |
| Retrieval hit rate | McNemar as above, or "unchanged by construction" (§3) |
| Held-out loss | Token-weighted mean of per-document differences, paired bootstrap over documents; gate metric only when both are `held_out` |

Bootstrap: 10,000 resamples of items, seed 0, percentile interval. Resampling items, not seeds,
puts question-sampling uncertainty into the interval: the question being asked is whether Saga
answers *questions like these* better, not only these 49. Seed noise enters through the per-item
means.

**Verdicts.** Per metric: `better` or `worse` when the interval excludes 0, `no difference`
otherwise. The primary metrics are sampled pass rate, sampled token F1, greedy pass rate,
retrieval hit rate, and held-out loss when it is a gate metric.

- **Win:** `better` on at least one primary metric after a Holm correction across the primary
  metrics (family-wise 5%).
- **Regression:** `worse` on any primary metric at the unadjusted 95% level.
- **Ship rule (ground rule 1):** a win and no regression.

The asymmetry is deliberate. A win must survive the multiple-metrics correction, while a
regression blocks at the plain 95% level, so noise is more likely to block a ship than to
justify one.

`compare --markdown` prints the table for the PR's progress-log row.

**Checking the procedure itself (A2 becomes this).** Two checks that the statistics do what they
claim, in the style of an A/A test:

- **Synthetic:** a unit test simulates paired item outcomes with no true difference (and with a
  known one) and checks that the intervals cover at about 95% and the McNemar test rejects at about
  5%.
- **Production against itself:** production re-run with seeds 10–19 and compared with its
  baseline must give `no difference` on every sampled metric. Greedy runs must be identical
  (determinism; a difference there is a bug, A6).

The seed-to-seed spread of each aggregate on production is recorded in its baseline as the
noise band that roadmap item A2 asked for.

## 8. Implementation plan

| PR | Scope | Who runs it |
|---|---|---|
| A1a | `grimoire_ai/llm/eval/baseline.py` (suite runner through `AgentRegistry`, with a `checkpoint` override on `build_engine`; file writer, item keys, stats: bootstrap and exact McNemar in NumPy, no new dependency); `scripts/eval/baseline.py run` / `compare [--markdown]`; `eval_quiz` seed fix; synthetic calibration test; tests with a tiny model | Code + unit tests |
| A1b | Held-out document list, `--exclude-list` in preprocessing, held-out loss evaluator, checkpoint `provenance` | Code + unit tests |
| A1c | Production's baseline (`evals/baselines/general-expansion-v1-dehedged.json`) and the A/A re-run; log row with timings | Maintainer (GPU) |

## 9. Decisions (accepted 2026-12-19)

1. **Measure the agent, not the checkpoint** (§3): the quiz runs with retrieval as in chat.
2. **Ten seeds** for the sampled run (about 490 generations of up to 256 tokens per baseline).
3. **Held-out documents** (§5): about 1% of each tier's tokens are removed from future pretraining
   corpora. Existing checkpoints get no gate on held-out loss.
4. **Checkpoint provenance** written by training from A1b on.
5. **Holm-corrected wins, unadjusted regressions** (§7).
6. **Responses stored** in committed baseline files (about 0.5 MB each).
7. **Retrieval for the baseline is production's lexical path.** Retrieval on the model's own
   embeddings is measured in A4 as its own suite run, not mixed into A1.
