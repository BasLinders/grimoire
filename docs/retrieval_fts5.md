# Disk-backed BM25 retrieval with tiers (C3 + C6)

Design note for roadmap items C3 (corpus index memory) and C6 (BM25 instead of Jaccard), which
this note merges into one track. Status: **accepted** (2026-12-27), decisions in §8; C3a
implemented (§7).

## 1. Goal

Get the right passage into Saga's prompt, from a corpus of any size, on a 16 GB machine.

Today neither holds. Saga's lexical index of all of `data/corpus/saga/` would need about 59 GiB of
RAM, so `agents.json` limits it to 70 rules and reference files (`corpus_include`, #234). Even
on those files, the right passage almost never reaches the prompt (§3).

## 2. How retrieval works today

Read from `grimoire_ai/corpus/` on 2026-12-27.

- **Unit.** Every unique stemmed 4-gram is an index entry. Its passage is a 200-character window
  of the original text around the first place it occurred.
- **Score.** Jaccard between the entry's 4-gram (at most 4 stems) and every stem of the question,
  stopwords included. Frequency only breaks ties.
- **Duplicates.** A 4-gram that occurs in several files keeps the first file's window only.

That design has five consequences that no threshold tuning can fix:

1. **A score ceiling.** A question with *q* distinct stems scores at most 4/*q*. The grappling
   quiz question has 9, so its best possible score is 0.44. CRAG's "Correct" threshold is 0.7,
   so for any question longer than five stems no passage is ever "Correct". Every such query
   triggers the corrective retry, and every surviving passage is "Ambiguous".
2. **Stopwords score.** "what", "is", "it" and "to" count as overlap, so "it is to the" matches as
   well as a rules term does.
3. **First-seen wins.** "armor class 15 natural" can only retrieve the first monster with that
   phrase.
4. **Windows without a subject.** A 200-character window around the Senses line doesn't contain
   the monster's name, so the model can't tell which monster the number belongs to.
5. **Possessives don't match.** The stemmer keeps the apostrophe: "creature's" becomes
   `creature'`, which never matches `creatur` from "creature". A question like "What is the
   Aboleth's Strength score?" loses its subject.

Memory: about 112 bytes of RAM per byte of text, measured on a 40-file sample, held in Python
dicts and sets. Unpickling a cached index recreates the same structure, so caching doesn't help.

## 3. Measured: today against a prototype

An offline probe on the 255 answerable items of the dev set (`evals/dev/open5e_dev.jsonl`), on
Saga's 70 files, no model involved. A **hit** means the top-k passages, joined as the prompt
joins them, contain the item's entity name and every keyword.

| Retriever | hit@1 | hit@3 | hit@5 | Per query |
|---|---|---|---|---|
| Jaccard on 4-grams (production) | 0.0% | 0.0% | 0.4% | 116 ms |
| FTS5 + BM25 prototype | 77.6% | 93.7% | 97.3% | 2 ms |

The prototype: paragraph chunks of at most 1,200 characters, each starting with its section
heading (`# Aboleth`); SQLite FTS5 with the Porter tokenizer; the question's non-stopword terms
OR-ed; `bm25()` with the heading column weighted 5×. Per template, hit@5 is 100% everywhere
except ability scores (26/30) and spell saving throws (22/25).

hit@1 is the comparable number: one chunk fits Saga's 512-token prompt, five don't. The dev set
favors any index over these files, because its gold passages come from them. The quiz and A3 are
the real test (§6).

**The whole corpus**, as a feasibility check: 526 MiB of text in 498,819 chunks, built in 29 s,
860 MiB on disk, flat memory, 54 ms for a worst-case query of common words.

FTS5 ships with Python's `sqlite3` (SQLite 3.50.4 here), with Porter stemming and `bm25()`: no
new dependency.

## 4. Design

### 4.1 `FtsCorpus`

A new class in `grimoire_ai/corpus/fts.py` with the interface `InferenceEngine` already uses:
`query(text, top_k) -> list[QueryResult]`, with `excerpt` set to the chunk and `source` to the
file. The engine, CRAG, the corrective retry, the router and the eval suite work unchanged.

- **Storage:** `{corpus_dir}/.cache/fts-<files hash>.sqlite`, one file per set of source files
  (like the lexical cache since #234). Rebuilt when a file is newer than the database.
- **Schema:** `fts5(heading, body, source UNINDEXED, tier UNINDEXED,
  tokenize='porter unicode61')`.
- **Query:** the question's terms minus the stopwords of `grounding.STOPWORDS`, each quoted (no
  FTS5 operator from user text reaches `MATCH`), OR-ed; ordered by `bm25(p, 5.0, 1.0)`.
- **Score:** `-bm25()` (FTS5 returns lower-is-better), so higher is better as `QueryResult`
  expects. Not normalized; see §4.4.

### 4.2 Chunking

Passages are the plan's 150–300 tokens (`hallucination_plan.md` Part 2):

- Split on blank lines. A paragraph whose first line is a heading (`#`, `===`) starts a chunk and
  sets the current heading.
- Merge paragraphs up to 1,200 characters; a longer paragraph is cut at sentence boundaries.
- Each chunk stores its heading in a separate column and begins with it in the excerpt, so the
  injected passage names its subject.

### 4.3 Tiers

`agents.json` gets an optional `retrieval` block. Without it, the backend is today's Jaccard over
`corpus_include` (ground rule 7: opt-in, backward compatible).

```json
"retrieval": {
    "backend": "fts5",
    "tiers": [
        {"name": "rules", "include": ["srd_*.txt", "open5e_*.txt", "5etools_*.txt", "dnd_*.txt",
                                      "encounter_*.txt", "dice_*.txt"]},
        {"name": "forum", "include": ["rpg_se_*.txt"], "fallback_below": 8.0}
    ]
}
```

- One FTS5 database holds every tier's files, with a `tier` column.
- `fallback_below` above is a placeholder; C3c fits it on the dev set (§4.4).
- Tier 1 is always searched. A later tier is searched only when the best score so far is below
  its `fallback_below`, and its results come after the earlier tiers' results.
- Files in no tier aren't indexed. Gutenberg books, the Forgotten Realms wiki, sourcebooks,
  Dragon magazine and the adventures stay pretraining text only. They're off-topic for a rules
  assistant, and as context they'd be distractors.

### 4.4 Thresholds

CRAG's thresholds (0.3 and 0.7) and the engine's `retrieval_threshold` are Jaccard values.
`CragFilter`'s own docstring already says thresholds depend on the backend. So:

- `agents.json` keeps `crag_lower_threshold` and `crag_upper_threshold` per agent. With
  `fts5`, they are BM25 values, and the tiers' `fallback_below` too.
- They are fitted on the dev set: the top-1 score of hits against misses, and a lower threshold
  that drops most misses while keeping most hits. Never fitted on the quiz (ground rule 3).
- This is also where C7's abstention threshold will be fitted.

No score normalization: a squashing function would only move the arbitrary choice elsewhere.

## 5. Scope cuts

- **No phrase or proximity queries.** OR of terms with BM25, plus the heading weight. Phrase
  boosts are a measured follow-up if the quiz shows a need.
- **No query expansion or synonyms.**
- **Semantic and hybrid retrieval stay A4.** Reciprocal-rank fusion of this backend and the
  model's own embeddings comes after this lands, against it as the baseline.
- **The reranker stays off** until measured on top of BM25 (A4).
- **No incremental updates.** A changed file set rebuilds the database (29 s for everything).

## 6. Measurement and go/no-go

| Step | Measure | Go if |
|---|---|---|
| Offline | hit@1/3/5 on the dev set with the real implementation | hit@1 ≥ 70% |
| Thresholds | Top-1 score distributions of hits and misses on the dev set | They separate; otherwise drop CRAG for this backend and record it |
| Ship (rules tier only) | A1 suite: Saga with `fts5` against production's A1c baseline, paired | Ground rule 1: a win, no regression; read with A8's wrong-answer rate and supported-token rate |
| Diagnostic | Dev set, `retrieved` against `oracle` (A8c's commands) | The gap closes against A8c's result |
| Forum tier | The same suite: rules only against rules plus the forum fallback | Ships only with a win and no rise in citation rate (A8): forum answers are where fabricated page references came from |

## 7. Implementation plan

| PR | Scope | Who runs it |
|---|---|---|
| C3a | `FtsCorpus`, chunker, cache file per file set, `retrieval.backend` in `agents.json` (single tier), tests; the probe as `scripts/eval/eval_retrieval_dev.py` with hit@k | Code and unit tests |
| C3b | Tiers with `fallback_below`; tests | Code and unit tests |
| C3c | Thresholds fitted on the dev set; Saga switched to `fts5` (rules tier); A1 comparison against A1c | Maintainer (GPU) |
| C3d | Forum tier against rules only | Maintainer (GPU) |

C6 is done with C3a. C3's option 3 (disk-backed index) is done with C3a.

**C3a as built.** Two things the prototype didn't do: setext headings (`Adventuring` over
`=====`, the SRD files' format) also start a chunk, and a database records its index version and
chunk size, so a chunker change rebuilds it. A database is built to a temporary file and moved
into place. The tier column is written (empty for now) so C3b needs no schema change.
`scripts/eval/eval_retrieval_dev.py` on Saga's 70 rules files (5.4 MiB):

| Backend | hit@1 | hit@3 | hit@5 | ms per query |
|---|---|---|---|---|
| FTS5 + BM25 | 76.9% | 93.3% | 98.4% | 2.3 |

Weakest template: ability scores (hit@1 23%, hit@5 87%). Most top-1 misses retrieve the right
entity, but its 5etools entry: a stub with name, size, type and CR and no stat block, often twice
(the same monster in `5etools_bestiary_0000` and `_0001`). BM25's length normalization ranks the
short stub above the full Open5e entry, which then comes second or third ("Adult Red Dragon's
Strength score": two stubs, then the stat block). Deduplicating identical passages, or leaving
the stub files out of the rules tier, is C3b's to measure. Top-1 BM25 scores (p10 / p50 / p90):
hits 13.6 / 18.6 / 28.6, misses (hit@1 false) 12.9 / 20.3 / 29.6, unanswerable 4.5 / 8.8 / 14.1.
So the top-1 score doesn't separate a hit from a miss (both name the right entity), but it does
separate answerable from unanswerable questions: what C3c and C7 fit their thresholds on.

**Changed in D8a** ([raft_data.md](raft_data.md) §5): a chunk under a sub-heading is led by
the whole heading path (`# Stone Giant`, `## Traits`), so it names its subject; the heading
column keeps the nearest heading. Index version 2. Dev set hit@1/3/5 now 78.4%/93.3%/98.4%.

**C3b as built.** `retrieval.tiers` in `agents.json` (with `fts5` only): a list of
`{"name", "include", "fallback_below"}`, validated when the registry loads. The first tier takes
no `fallback_below`; every later tier needs one; names are unique; unknown keys are refused. A
file belongs to the first tier whose patterns match its name, after `corpus_include`; files in no
tier aren't indexed, and `corpus_files()` (and so the baseline's corpus manifest) lists only the
tiered files. One database holds every tier. The tier assignment is stored in it, so a changed
assignment rebuilds it, and it is part of the cache file's name, so two agents with the same
files in different tiers keep separate databases. Databases from C3a carry no assignment and
stay valid for agents without tiers. Baselines record the tiers, and `compare` counts them in its
same-retrieval check.

One change from §4.3: there, a fallback tier's results "come after the earlier tiers' results".
That doesn't work, because the engine keeps only the first `top_k` passages. The earlier tiers
always return `top_k` passages when anything matches, so a fallback placed after them would
never reach the prompt. As built, the passages of the last tier searched come first, then those
of the tier before it, each best first, cut at `top_k`. A fallback tier is searched only when
the best score so far is below its `fallback_below`, so every passage it goes ahead of scored
below that threshold. When the first tier answers, nothing changes.

Not built: deduplicating identical passages. The stub question can be measured without it:
`evals/agents/saga-fts5-no-stubs.json` is `saga-fts5.json` with the four 5etools bestiary files
left out of the rules tier, and `scripts/eval/eval_retrieval_dev.py --registry PATH` scores an
agent's retrieval as configured:

```bash
python scripts/eval/eval_retrieval_dev.py --registry evals/agents/saga-fts5.json \
    --out evals/retrieval/open5e_dev-fts5.json
python scripts/eval/eval_retrieval_dev.py --registry evals/agents/saga-fts5-no-stubs.json \
    --out evals/retrieval/open5e_dev-fts5-no-stubs.json
```

If hit@1 rises with hit@5 unchanged, the stubs leave the rules tier in C3c.

## 8. Decisions (accepted)

1. **SQLite FTS5 instead of an in-memory BM25** (`rank_bm25` or our own). On disk, flat memory,
   standard library, and fast enough (§3).
2. **Paragraph chunks of up to 1,200 characters, each led by its heading**, instead of 4-gram
   windows.
3. **Raw BM25 scores with per-agent thresholds fitted on the dev set**, instead of normalized
   scores.
4. **Tiers in `agents.json`**: rules always; RPG Stack Exchange as a fallback only if it measures
   as a win; everything else never retrieved.
5. **Opt-in.** Jaccard stays the default until C3c's comparison; the production switch is its own
   PR with a baseline.
6. **C3 and C6 as one track.**

## References

- Robertson, S. and Zaragoza, H. (2009). *The Probabilistic Relevance Framework: BM25 and
  Beyond*. Foundations and Trends in Information Retrieval 3(4).
- SQLite FTS5 extension: https://www.sqlite.org/fts5.html (`bm25()`, column weights, the
  `porter` tokenizer).
- Yan, S. et al. (2024). *Corrective Retrieval Augmented Generation* (CRAG), arXiv:2401.15884.
