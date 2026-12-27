# `corpus_include` file-name filter for an agent's retrieval corpus

An agent in `agents.json` can set `"corpus_include": ["srd_*.txt", ...]`: only the `.txt` files of
its `corpus_dirs` whose names match one of the patterns (case-insensitive) are indexed for
retrieval and agent routing. Without it, every `.txt` file is indexed, as before. A value that
isn't a list of non-empty strings is refused when `agents.json` loads.

The lexical index cache is now one file per set of source files,
`{corpus_dir}/.cache/lexical-<hash>.pkl`, instead of one `lexical.pkl` per directory, which a
narrowed file set would have loaded as if it were fresh. An old `lexical.pkl` is no longer read
and can be deleted.
