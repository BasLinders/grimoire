# Retrieval-shaped fine-tune data for Open5e questions

`scripts/finetune/build_raft_data.py` builds `open5e_raft.jsonl` from the Open5e passages: the
existing Open5e questions plus twelve new question types (size, alignment, hit dice, speed by
mode, senses, skills, damage resistances, traits, Multiattack; concentration, ritual, higher
levels), each with a context the way BM25 retrieval over the rules files would give it, the
answering passage among unrelated ones. About 15% of the examples get only unrelated passages
and "I can't find that in my sources." as their answer. Contexts are trimmed so every example
fits the 512-token window. It also writes two candidate mixes of production's fine-tune data
(with the Open5e rows replaced, and also with the forum rows' contexts removed) and a manifest
of counts and hashes. It refuses to write when a question also occurs in the dev set or the
quiz.

`evals/agents/saga-fts5.json` is a registry for measurement runs: Saga with BM25 retrieval over
the rules files.
