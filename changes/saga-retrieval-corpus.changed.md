# Saga retrieves from its rules and reference files only

Saga's `agents.json` entry now sets `corpus_include` to the SRD, Open5e, 5etools, `dnd_*`,
encounter and dice reference files (70 files, 5.4 MiB) instead of indexing all of
`data/corpus/saga/`. That directory is also the pretraining corpus (538 MiB with Gutenberg books,
RPG Stack Exchange and wiki dumps), whose lexical index needs about 59 GiB of RAM and couldn't be
built on a 16 GB machine; the narrowed index builds in seconds in about 0.25 GiB. Retrieved
passages now come only from rules and reference text. Pretraining is unaffected: it reads the
directory through `grimoire-preprocess`, not `agents.json`.
