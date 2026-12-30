# Setting Up Inference

This guide covers running a trained Grimoire model: as a named agent, from Python, in the
terminal chat, in the chat app, or in Docker.

You need a checkpoint (`.pt`) and the tokenizer (`bpe.json`) it was trained with. No checkpoint
ships with the repository; [setup-training.md](setup-training.md) shows how to train one.

---

## Prerequisites

| Requirement | Minimum | Notes |
|---|---|---|
| Python | 3.10 | |
| RAM | 4 GB | More for a large retrieval corpus |
| GPU | none (CPU works) | CUDA, or MPS on Apple Silicon, is picked automatically when available |

---

## 1. Install

```bash
git clone https://github.com/BasLinders/grimoire.git
cd grimoire
pip install -e "."          # add the ui extra for the chat app: pip install -e ".[ui]"
```

For an NVIDIA GPU, install a CUDA build of PyTorch first; for a CPU-only Linux machine, the
CPU wheel (see [setup-training.md §1](setup-training.md#1-install)). Apple Silicon needs nothing
extra. The `encoder` extra adds the MiniLM / MPNet encoders and cross-encoder rerankers, and
`quantize` adds torchao for int8 quantization.

Every way of running the model picks CUDA if available, then MPS, then CPU. Pass
`device="cpu"` to `InferenceEngine` to override.

---

## 2. Load a named agent

`agents.json` in the project root maps agent names to a checkpoint, tokenizer, optional
retrieval corpus and generation settings. `AgentRegistry` builds an engine from an entry in one
call:

```python
from grimoire_ai.agents.registry import AgentRegistry
from grimoire_ai.state.conversation import ConversationState

engine = AgentRegistry("agents.json").build_engine("saga")

state = ConversationState()
print(engine.chat("What happens when a creature is grappled?", state))
```

The repository's own entry for Saga:

```json
{
    "saga": {
        "display_name": "Saga",
        "description": "D&D rules, encounter mathematics, and data-science assistant.",
        "checkpoint":   "checkpoints/finetune/general-expansion-v1-dehedged/step_0013213.pt",
        "vocab":        "data/tokenizer/bpe.json",
        "gen_config": {
            "max_new_tokens": 256,
            "temperature": 0.8,
            "top_k": 50,
            "top_p": 0.9,
            "repetition_penalty": 1.3,
            "loop_guard_max_repeats": 3,
            "loop_guard_max_period": 16,
            "loop_guard_template_match_ratio": 0.6
        },
        "crag": true,
        "corrective_retry": true
    }
}
```

Point `checkpoint` at your own file. Paths are resolved relative to `agents.json`'s directory.

| Field | Required | Meaning |
|---|---|---|
| `display_name` | yes | Name shown in the chat app |
| `checkpoint` | yes | Model checkpoint (`.pt`) |
| `vocab` | yes | Tokenizer (`bpe.json`) the checkpoint was trained with |
| `description` | no | Shown in the chat app when the agent loads |
| `gen_config` | no | Default generation settings: any field of `GenerationConfig` ([§5](#5-generation-settings)) |
| `corpus_dirs` | no | Directories whose `.txt` files form the retrieval corpus. Without it, the agent answers from its weights alone |
| `corpus_include` | no | File-name patterns (case-insensitive `fnmatch`); only matching `.txt` files are indexed |
| `retrieval` | no | `{"backend": "lexical"}` (default) or `{"backend": "fts5"}`, optionally with `tiers` ([§4](#bm25-tiers)) |
| `crag` | no | Classify each retrieved passage and drop or demote weak ones |
| `crag_lower_threshold` / `crag_upper_threshold` | no | CRAG's score cut-offs, default 0.3 / 0.7 (meant for lexical scores) |
| `corrective_retry` | no | Retry retrieval once with a wider pool when no passage clears CRAG's upper threshold. Needs `crag` |
| `lora_path` | no | A `.lora` adapter applied on top of the checkpoint |

**Saga answers without retrieval for now.** Its entry has no `corpus_dirs`, so `crag` and
`corrective_retry` have nothing to act on. Lexical retrieval measured worse than none: quiz pass
rate 12.0% with it against 20.8% without, because it rarely found the right passage and the
model copies what it is given. Retrieval comes back once a backend beats the no-retrieval
baseline. To retrieve anyway, give the agent a corpus, for example the rules and reference files
of the Saga corpus:

```json
"corpus_dirs":    ["data/corpus/saga/"],
"corpus_include": ["srd_*.txt", "open5e_*.txt", "5etools_*.txt", "dnd_*.txt",
                   "encounter_*.txt", "dice_*.txt"],
"retrieval":      {"backend": "fts5"}
```

Use `corpus_include` when the directory also holds pre-training text. The full production Saga
directory (538 MiB, including books and forum dumps) would need an estimated 59 GiB of RAM as a
lexical index. These six patterns select its 70 rules and reference files (5.4 MiB), which index
in seconds.

`build_engine(key, checkpoint=PATH)` swaps in another checkpoint with everything else as
configured: that is how the eval suite measures a candidate as the agent.

---

## 3. Python API without an agent

```python
from grimoire_ai.llm.inference.engine import InferenceEngine
from grimoire_ai.state.conversation import ConversationState

engine = InferenceEngine(
    checkpoint_path="checkpoints/saga/step_0000300.pt",
    tokenizer_path="data/tokenizer/bpe.json",
)

# Single turn
print(engine.respond("What is the speed of a grappled creature?"))

# Multi-turn: the state carries the history into every prompt
state = ConversationState()             # keeps at most max_turns=20 turns
r1 = engine.chat("What happens when a creature is grappled?", state)
r2 = engine.chat("How do I escape the grapple?", state)
```

`chat_stream(query, state)` yields the reply as it is generated. A bare `InferenceEngine` uses
`GenerationConfig()` defaults: 128 new tokens, temperature 1.0, no repetition penalty, which
differ from an agent's `gen_config`. Pass `gen_config=` to the constructor or to each call
([§5](#5-generation-settings)).

The prompt is packed newest-first: retrieved context between `<SEP>` markers, then the turns,
then the current query. When the token budget runs out, the oldest turns are dropped first, then
the context is trimmed; the current query is always kept.

Any checkpoint from `grimoire-train`, `grimoire-finetune` or `finetune_saga.py` loads this way,
since it stores its own model configuration. A pre-trained checkpoint that hasn't been fine-tuned
continues the text instead of answering. A `.lora` file is not a checkpoint: load it on top of
its base with `engine.load_lora(path)`.

---

## 4. Retrieval

With a corpus attached, the engine retrieves passages for each query and puts them in the
prompt. There are three retrievers; all return `QueryResult` objects (`score`, `source`,
`excerpt`), so the rest of the pipeline treats them alike.

| Retriever | Scores | Memory | Use |
|---|---|---|---|
| Lexical (`GrimoireCorpus`): Jaccard on stemmed 4-grams | 0 to 1 | Whole index in RAM | Default for agents; small corpora |
| BM25 (`FtsCorpus`): SQLite FTS5 over heading-led passages of up to 1,200 characters | BM25, unbounded | On disk | Large corpora. Best measured: on the dev set it finds the answering passage in the top 5 for 98% of questions, against 0.4% for Jaccard ([retrieval_fts5.md](retrieval_fts5.md)) |
| Semantic (`SemanticRetriever`): cosine similarity of embeddings | −1 to 1 | Vectors in RAM | The model's own embeddings, or MiniLM / MPNet with the `encoder` extra |

Measure a corpus with `python scripts/eval/eval_retrieval_dev.py` (no model needed).

### Semantic retrieval with the model's embeddings

```python
from pathlib import Path

documents = [
    (path.read_text(encoding="utf-8"), path.stem)
    for path in sorted(Path("data/corpus/saga/").glob("*.txt"))
]
engine.build_semantic_corpus(documents)   # replaces engine.corpus
engine.retrieval_threshold = 0.0
```

Each document is split into passages of about 400 characters at paragraph boundaries. Each
passage is embedded by the transformer (mean-pooled final hidden states, L2-normalized), and the
query is embedded the same way. Embedding runs at load time and takes a while for a large corpus
on CPU. Retrieval quality depends on the checkpoint: early in training, scores are similar for
every passage.

### Lexical retrieval

```python
from grimoire_ai.corpus.corpus import GrimoireCorpus

corpus = GrimoireCorpus()
corpus.add_text("A grappled creature has its speed reduced to zero.", source="srd_conditions")

engine = InferenceEngine(
    checkpoint_path="checkpoints/saga/step_0000300.pt",
    tokenizer_path="data/tokenizer/bpe.json",
    corpus=corpus,
)
print(engine.respond("What happens when a creature is grappled?", top_k_corpus=3))
```

The index is built from stemmed n-grams, but the prompt gets an excerpt of the original text.

### BM25 tiers

With `fts5`, `tiers` splits an agent's files into tiers searched in order. The first is always
searched; a later one only when the best score so far is below its `fallback_below`:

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

- A file belongs to the first tier whose `include` patterns match its name (case-insensitive,
  after `corpus_include`). Files in no tier aren't indexed.
- The first tier takes no `fallback_below`; every later tier needs one. It is a BM25 score, so
  its value depends on the corpus. The 8.0 above is a placeholder until thresholds are fitted on
  the dev set (roadmap C3c).
- A fallback tier is searched because the tiers before it found nothing good, so its passages go
  ahead of theirs in the prompt.
- One database holds every tier. A changed tier assignment rebuilds it.

To measure an agent's retrieval as configured, tiers included, use
`python scripts/eval/eval_retrieval_dev.py --registry agents.json --agent saga`.

### Retrieval threshold

`retrieval_threshold` gates retrieval on the top result's score: at or above it, passages go into
the prompt; below it, the engine answers without context, so small talk ("thanks, that helped")
doesn't get unrelated passages. `None` (the default) always injects. The value depends on the
retriever's scale: around 0.0 for cosine scores, a small positive value (for example 0.1) for
lexical scores. BM25 scores have no fixed scale, and CRAG's default thresholds don't apply to
them either: leave `crag` off with `fts5` until thresholds are fitted for it.

```python
engine.retrieval_threshold = 0.15   # more selective
engine.retrieval_threshold = None   # always inject
```

`respond()` and `chat()` retrieve 5 passages by default (`top_k_corpus`).

---

## 5. Generation settings

```python
from grimoire_ai.llm.inference.sampler import GenerationConfig

config = GenerationConfig(
    max_new_tokens=256,
    temperature=0.8,         # higher = more varied, lower = more focused
    top_k=50,                # sample from the 50 most likely tokens only
    top_p=0.9,               # and from the smallest set covering 90% probability
    repetition_penalty=1.3,  # discount tokens already generated (1.0 = off)
    loop_guard_max_repeats=3,  # forbid extending a loop past 3 repeats (0 = off)
)
print(engine.respond("Explain advantage and disadvantage.", gen_config=config))
```

| Field | Default | Notes |
|---|---|---|
| `max_new_tokens` | 128 | Generation also stops at `<EOS>` |
| `temperature` | 1.0 | Near 0 is greedy |
| `top_k` / `top_p` | 50 / 0.9 | 0 / 1.0 disable them |
| `repetition_penalty` | 1.0 | Small models loop easily; Saga uses 1.3 |
| `adaptive_temperature` | `False` | Sets temperature per token from the model's confidence; ignores `temperature` |
| `loop_guard_max_repeats` | 0 (off) | Hard-bans the token that would extend a repeating loop |
| `loop_guard_max_period` | 4 | Longest repeating block checked, in tokens; Saga uses 16 to catch repeated sentences |
| `loop_guard_template_match_ratio` | 1.0 | Below 1.0 also catches loops that change a value each cycle; Saga uses 0.6 |

Other engine options, set on the constructor or as attributes after loading:

| Option | Does |
|---|---|
| `math_tool=MathTool()` | Computes arithmetic in the query and puts the result in the context; resolves `<TOOL:python>` tags in replies |
| `stat_block_constraint=StatBlockConstraint(engine.tokenizer)` | Restricts generated Challenge Rating, XP, AC and HP values to well-formed ones |
| `reranker=…`, `rerank_candidates=20` | Rescores a wider candidate pool with a cross-encoder (`encoder` extra) |
| `quantize=True` | int8 quantization of linear layers; CPU only, not with LoRA |

---

## 6. Chat app

```bash
grimoire-chat-ui            # or: python -m grimoire_ai.ui.chat_app
```

It opens `http://localhost:7861`, separate from the training app (`grimoire-ui`, port 7860).
Settings are in the sidebar:

- **Select agent** lists the agents in `agents.json`, with **Auto-route** first: Auto-route
  sends each query to the agent whose corpus matches it best (above the **Routing threshold**),
  falling back to the first agent. Choosing an agent fills the generation sliders and the loop
  guard checkbox from its `gen_config`. Click **Load agent**.
- **Load checkpoint manually** loads any `.pt` with a vocabulary, an optional **Corpus
  directory** (every `.txt` file in it), int8 quantization, a LoRA adapter, the math tool and the
  stat-block constraint. Click **Load model**.
- **Retrieval configuration** applies to both: the **Embedding backend** (Model, MiniLM, MPNet or
  Lexical), the **Retrieval threshold** (default 0.0; −1.0 always injects), a reranker, and a
  CRAG filter with its two thresholds.
- **Generation controls**: adaptive temperature, temperature, top-k, top-p, max new tokens
  (default 128), and **Prevent repetition loops**.
- **Dataset builder** saves good exchanges as fine-tune pairs to a JSONL file.

How a loaded agent relates to its `agents.json` entry:

- **Generation.** Each reply starts from the agent's `gen_config`. The sidebar overrides
  temperature, top-k, top-p, max new tokens and adaptive temperature; everything else, such as
  `repetition_penalty`, keeps the agent's value. The loop guard checkbox turns the guard on or off,
  with the agent's loop settings when it has them (the defaults otherwise: 3 repeats, 4-token
  blocks). Auto-route uses the default agent's `gen_config`. A manually loaded checkpoint starts
  from `GenerationConfig()` defaults.
- **Retrieval.** **Lexical (Jaccard)** uses the agent's retrieval as configured. Model, MiniLM or
  MPNet replace a lexical corpus with a semantic index over the same files (`corpus_dirs` filtered
  by `corpus_include`). An agent with `"backend": "fts5"` keeps BM25 whichever you choose; the
  status line says so.

Semantic indexes are cached in the corpus directory (`.semantic_index/`, or one directory per
external encoder; an agent's filtered file set gets its own, suffixed with a hash), keyed by the
files, the checkpoint and the LoRA adapter. Only the first load embeds the corpus.

---

## 7. Terminal chat

```bash
# Without retrieval
grimoire-chat --checkpoint checkpoints/saga/step_0000300.pt

# Lexical retrieval from a directory, with a routing threshold
grimoire-chat --checkpoint checkpoints/saga/step_0000300.pt \
    --corpus-dir data/corpus/saga/ --encoder lexical --retrieval-threshold 0.1
```

`grimoire-chat` is `python -m grimoire_ai.cli.chat`. It doesn't read `agents.json`: its settings
come from its flags only.

| Flag | Default | Description |
|---|---|---|
| `--checkpoint` | required | Checkpoint (`.pt`) |
| `--vocab` | `data/tokenizer/bpe.json` | Tokenizer |
| `--corpus-dir` | none | Directory whose `.txt` files are the corpus (all of them; there is no filter) |
| `--encoder` | `model` | `model` (the checkpoint's embeddings), `minilm`, `mpnet` (`encoder` extra) or `lexical` |
| `--retrieval-threshold` | none (always inject) | Minimum top score for context to be injected |
| `--top-k-corpus` | 3 | Passages retrieved per query |
| `--max-turns` | 20 | Turns kept in the history |
| `--temperature` / `--top-k` / `--top-p` | 0.8 / 50 / 0.9 | Sampling |
| `--max-new-tokens` | 256 | Reply length limit |
| `--loop-guard` | off | Ban repetition loops (3 repeats) |
| `--loop-guard-max-period` / `--loop-guard-template-match-ratio` | 4 / 1.0 | Loop guard settings, as in [§5](#5-generation-settings) |
| `--math-tool` | off | Math tool |
| `--stat-block-constraint` | off | Stat-block constraint |

There is no repetition-penalty flag. The corpus is indexed or embedded at every start, so point
`--corpus-dir` at a small directory: the seed corpus is fine; a directory of hundreds of MiB is
not.

In the chat: `/clear` resets the history, `/history` prints it, `/quit` exits.

---

## 8. Docker

One CPU image runs both apps:

```bash
docker compose up --build
# training/eval: http://localhost:7860
# chat:          http://localhost:7861
```

`docker-compose.yml` mounts `data/`, `checkpoints/` and `agents.json` from the host, so they
persist across rebuilds; paths in `agents.json` must point inside those mounts. `docker compose
up chat` starts only the chat app. For CUDA, see the comments at the top of the `Dockerfile`.
Docker on macOS can't use the GPU.

To run the model in llama.cpp instead, export it to GGUF with
`scripts/export/export_gguf.py` (GQA checkpoints only; commands on the [home page](index.md)).

---

## 9. Troubleshooting

**`FileNotFoundError: Checkpoint not found: …`**
Check the path; in `agents.json` it is relative to the file's directory. Every training run
saves its final step, so the last `step_*.pt` in the output directory is the finished model.

**Garbled output**
The tokenizer doesn't match the checkpoint. Use the `bpe.json` the model was trained with.

**The model continues the question instead of answering**
The checkpoint was pre-trained but not fine-tuned. Fine-tune it
([setup-training.md §5](setup-training.md#5-fine-tune)).

**Replies repeat themselves**
Raise `repetition_penalty` (1.2–1.3) and enable the loop guard (`loop_guard_max_repeats=3`;
`loop_guard_max_period=16` and `loop_guard_template_match_ratio=0.6` for repeated sentences), as
Saga's `gen_config` does. A lower temperature also helps.

**Replies are cut off**
Raise `max_new_tokens`.

**Retrieved context never appears**
Check that a corpus is attached (`engine.corpus`) and compare `engine.retrieval_threshold` with
the scores your retriever returns: above them, every query goes without context. Set it lower,
or to `None` to always inject. With a CRAG filter, passages scoring below the lower threshold are
dropped too.

**Loading takes long with semantic retrieval**
The corpus is being embedded. That takes minutes on CPU for a large corpus; the chat app caches
the result for the next load.

**Out of memory building an index**
A lexical index of a large directory is held entirely in RAM. Filter files with
`corpus_include`, or use the `fts5` backend, which stays on disk.

**CUDA out of memory**
A 25M-parameter model is about 100 MB in fp32 and fits easily in 4 GB of VRAM. If something
else holds the GPU, pass `device="cpu"`.

**Slow generation on CPU**
Expected. The KV cache means each new token needs one token's forward pass, not one over the
whole sequence, but a CPU is still far slower than a GPU. On CPU, `quantize=True` (the
**int8 quantization** checkbox in the chat app) speeds it up.
