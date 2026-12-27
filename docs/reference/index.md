# API reference

Grimoire is a learning project, not a library with a stable API: these pages document the entry
points you need to build an engine, chat, train and evaluate from Python. Names can change in
any minor release; breaking changes are listed in the [changelog](../changelog.md).

| Module | What it does |
|---|---|
| [`grimoire_ai.agents.registry`](agents.md) | `AgentRegistry`: reads `agents.json` and builds a ready `InferenceEngine` (checkpoint, corpus, CRAG, generation config) |
| [`grimoire_ai.llm.inference.engine`](engine.md) | `InferenceEngine`: `respond()`, `chat()`, `chat_stream()`, `embed()`, `build_semantic_corpus()` |
| [`grimoire_ai.state.conversation`](conversation.md) | `ConversationState`: rolling multi-turn history packed into the prompt |
| [`grimoire_ai.llm.model`](model.md) | `TransformerConfig`, `GrimoireTransformer` and LoRA adapters |
| [`grimoire_ai.llm.tokenizer`](tokenizer.md) | `BytePairEncoder` and the special tokens |
| [`grimoire_ai.corpus`](corpus.md) | `GrimoireCorpus`: the lexical n-gram index and Jaccard retrieval; `FtsCorpus`: BM25 over SQLite FTS5 |
| [`grimoire_ai.llm.eval.baseline`](baseline.md) | The pinned eval suite: baseline files and paired comparison ([design](../eval_baseline.md)) |
