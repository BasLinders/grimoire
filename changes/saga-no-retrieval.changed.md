# Saga answers without retrieval

Saga's `agents.json` entry no longer has a corpus, so it answers from its weights alone. Its
lexical retrieval (Jaccard on stemmed 4-grams) made quiz answers measurably worse: sampled pass
rate 12.0% with retrieval against 20.8% without, a paired difference of −8.8 points (95% CI −14.3
to −4.1), and greedy 12.2% against 26.5%. It rarely retrieved the right passage, and the model
copies what it's given. Before this release, Saga's entry indexed all of `data/corpus/saga/`, which
also couldn't be built on a 16 GB machine (about 59 GiB of index).

Retrieval comes back when disk-backed BM25 retrieval (roadmap C3) beats the no-retrieval
baseline, `evals/baselines/general-expansion-v1-dehedged-no_ctx.json`. To retrieve anyway, give
the agent `corpus_dirs` and `corpus_include` again (see `docs/setup-inference.md`). Baselines of an
agent without a corpus record no retrieval run, and `compare` then leaves the retrieval hit rate
out and says so.
