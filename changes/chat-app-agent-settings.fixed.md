# the chat app runs an agent with its `agents.json` settings

Chatting with an agent in the chat app (`grimoire-chat-ui`) now uses the agent's `gen_config`.
The sidebar sets temperature, top-k, top-p, max new tokens and adaptive temperature; every other
field keeps the agent's value. Before, each turn started from `GenerationConfig()` defaults, so
Saga ran without its `repetition_penalty` of 1.3. The **Prevent repetition loops** checkbox is
now ticked when the agent has the loop guard on and keeps the agent's loop settings (Saga's
16-token blocks and 0.6 template match ratio), not the defaults (4 and 1.0). This also applies
to Auto-route, which uses the default agent's `gen_config`. A manually loaded checkpoint
behaves as before.

Loading an agent with a semantic embedding backend (Model, MiniLM or MPNet) now indexes only the
files its `corpus_include` selects; before, it embedded every `.txt` file in `corpus_dirs`. Such
a filtered index is cached in its own directory (`.semantic_index-<hash>`, or
`.semantic_index_external_<encoder>-<hash>`). An agent with `"retrieval": {"backend": "fts5"}`
now keeps its BM25 retrieval whichever embedding backend is selected; the status line says so.
