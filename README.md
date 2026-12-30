# Grimoire

**Grimoire** is a small language model engine built from scratch: tokenizer, transformer, training
loop, fine-tuning, retrieval and inference are all hand-written. It runs on consumer hardware (CPU,
NVIDIA CUDA or Apple Silicon MPS) with no cloud services. A retrieval engine grounds answers in a
text corpus, the transformer writes the reply, and a router decides per query whether a retrieved
passage goes into the prompt.

Grimoire is domain-agnostic. An **agent** is a named configuration in `agents.json`: a corpus, a
checkpoint and generation defaults. The first agent is **Saga**, which covers Dungeons & Dragons
5e rules, encounter mathematics, and probability.

This is a learning project. Documentation: [baslinders.github.io/grimoire](https://baslinders.github.io/grimoire/).
Version and changes: [changelog](https://baslinders.github.io/grimoire/changelog/). Plan of record:
the [roadmap](https://baslinders.github.io/grimoire/roadmap/).

## Current state

- **Production is `small-25M`**, a 25M-parameter Saga checkpoint (`general-expansion-v1-dehedged`).
  **No checkpoint ships with the repository**: you train your own (see Quickstart).
- **Saga answers without retrieval for now.** Measured on the quiz, its lexical retrieval
  (Jaccard on stemmed 4-grams) made answers worse: 12.0% pass rate with it, 20.8% without, because
  it rarely finds the right passage and the model copies what it's given. So `agents.json` gives
  Saga no corpus until disk-backed BM25 retrieval (roadmap C3) beats the no-retrieval baseline.
  The CLI and chat UI can still retrieve from a corpus directory you pass them. Details:
  [architecture](https://baslinders.github.io/grimoire/architecture/#retrieval-today).
- **Saga makes things up on domain facts**, as a 25M model will, mostly when retrieval misses or
  is ignored. The plan for that is [hallucination plan](https://baslinders.github.io/grimoire/hallucination_plan/).
- **Evaluation:** a pinned suite with committed baseline files and paired comparisons
  ([eval suite design](https://baslinders.github.io/grimoire/eval_baseline/)). The quiz has 49 items, so only differences
  of about 18 points or more are detectable.

## Quickstart

Requires Python 3.10 or newer. For CUDA and Apple Silicon setup, see
[training setup guide](https://baslinders.github.io/grimoire/setup-training/).

```bash
pip install -e ".[ui]"

# 1. Build the minimal Saga seed corpus (the D&D 5e SRD plus math references)
python scripts/corpus/build_saga_corpus.py

# 2. Train a BPE tokenizer and tokenize the corpus (trains data/tokenizer/bpe.json if missing)
grimoire-preprocess --input data/corpus/saga/

# 3. Pre-train (writes checkpoints/step_*.pt; --config sets model size, steps and more)
grimoire-train

# 4. Fine-tune on the seed Q&A set
python scripts/finetune/validate_finetune_data.py \
    --data scripts/finetune/data/saga_v1.jsonl --vocab data/tokenizer/bpe.json
python scripts/train/finetune_saga.py \
    --checkpoint checkpoints/step_XXXXXXX.pt --vocab data/tokenizer/bpe.json

# 5. Point "checkpoint" in agents.json at the result (checkpoints/saga/step_*.pt), then chat
grimoire-chat-ui        # http://localhost:7861
```

The seed corpus is enough to run the pipeline, and far smaller than production's. Rebuilding the
full corpus (scrapers, dedup, source weighting) and the production fine-tune data is described in
[training setup guide](https://baslinders.github.io/grimoire/setup-training/).

## How it works

```mermaid
flowchart TD
    A([User message]) --> B[ConversationState\nrolling turn history]
    B --> C[Retriever\nlexical Jaccard, BM25\nor embeddings]
    C --> K[CRAG filter\noptional corrective retry]
    K --> R{Router\ntop score ≥ threshold?}
    R -->|yes: inject passage| E
    R -->|no: answer from weights| E
    B -->|packed prompt ids| E[GrimoireTransformer\nPromptBuilder → KV-cache sampler]
    E --> F([Response])
    F --> B
```

Prompt format, packed newest-first within the token budget. If the budget runs out, the oldest
turns go first, then the context is trimmed; the current query is always kept.

```
<BOS> [<SEP> {corpus context} <SEP>] <USR> q1 <AST> a1
                                     <USR> q2 <AST> a2
                                     …
                                     <USR> current query <AST>
```

**Main components**

| Area | What's there |
|---|---|
| Tokenizer | Byte-level BPE, vocab 16,384; `extend()` grows the vocabulary without changing existing ids |
| Model | Decoder-only transformer: RMSNorm, RoPE, SwiGLU, GQA (MLA optional), tied output head; presets 25M / 85M / 250M; optional multi-token prediction and RETRO-style cross-attention |
| Training | AdamW with warmup and cosine decay, AMP, SDPA, `torch.compile`, gradient checkpointing, SWA, source- or difficulty-weighted sampling; response-only fine-tuning; LoRA adapters |
| Retrieval | Lexical n-gram index, disk-backed BM25 (SQLite FTS5) with fallback tiers, semantic retriever with a persistent index, cross-encoder reranker, CRAG, retrieval router, multi-agent routing |
| Inference | KV cache, adaptive temperature, repetition-loop guard, stat-block constraint, math tool, int8 quantization, experimental scoped kNN-LM |
| Data | Scrapers (Open5e, 5etools, Gutenberg, Stack Exchange RPG, Fandom wikis, Wikipedia and more), MinHash dedup, quality filter, EntiGraph synthesis, fine-tune data builders and dehedging |
| Evaluation | Perplexity, retrieval hit rate, keyword and token-F1 quiz; pinned baseline suite with paired statistics |

Every component, the presets and the training details: [architecture](https://baslinders.github.io/grimoire/architecture/).

## Usage

### Terminal chat

```bash
# Without retrieval, as the Saga agent runs today
grimoire-chat --checkpoint checkpoints/saga/step_0000300.pt

# Lexical retrieval from the seed corpus, with a routing threshold
grimoire-chat --checkpoint checkpoints/saga/step_0000300.pt \
    --corpus-dir data/corpus/saga/ --encoder lexical --retrieval-threshold 0.1

# The model's own embeddings (the default encoder)
grimoire-chat --checkpoint checkpoints/saga/step_0000300.pt \
    --corpus-dir data/corpus/saga/ --retrieval-threshold 0.0
```

`grimoire-chat` indexes every `.txt` file in `--corpus-dir` at each start and doesn't read
`agents.json`. That is fine for the seed corpus. A full scraped corpus (hundreds of MiB) needs an
agent with `corpus_include` or the `fts5` backend instead; see the
[inference setup guide](https://baslinders.github.io/grimoire/setup-inference/).

`--vocab` defaults to `data/tokenizer/bpe.json`. Other flags: `--math-tool`, `--loop-guard`,
`--stat-block-constraint`, `--temperature`, `--top-k`, `--top-p`. In the chat: `/clear`,
`/history`, `/quit`.

### Python API

```python
from grimoire_ai.agents.registry import AgentRegistry
from grimoire_ai.state.conversation import ConversationState

engine = AgentRegistry("agents.json").build_engine("saga")  # checkpoint, corpus, CRAG, gen config

state = ConversationState()
r1 = engine.chat("What happens when a creature is grappled?", state)
r2 = engine.chat("How do I escape the grapple?", state)  # sees the previous turn
```

To use semantic retrieval on an engine, pass documents as text, optionally with a source label:

```python
from pathlib import Path

docs = [(p.read_text(encoding="utf-8"), p.name) for p in Path("data/corpus/saga").glob("*.txt")]
engine.build_semantic_corpus(docs)  # replaces engine.corpus
engine.retrieval_threshold = 0.0
```

### Apps

| Command | App |
|---|---|
| `grimoire-ui` | Training and evaluation, http://localhost:7860: Preprocess, Pre-train, Fine-tune, Scale (Chinchilla calculator), Evaluate, Ingest, Corpus tabs |
| `grimoire-chat-ui` | Chat, http://localhost:7861: agent selector or manual checkpoint, retrieval and generation controls, math tool, dataset builder for fine-tune pairs |

Both need the `ui` extra.

### Other entry points

| Command | Does |
|---|---|
| `grimoire-preprocess` | Train or extend the tokenizer, tokenize a corpus, quality filter, source weights (`--weight-pattern`) |
| `grimoire-train` / `grimoire-finetune` | Pre-train / fine-tune (`grimoire-train --resume` grows a checkpoint's embedding for an extended vocabulary) |
| `python -m grimoire_ai.corpus.ingest --source <url, file or dir> --output data/raw/` | Ingest web pages, PDF, DOCX, Markdown (PDF, DOCX and HTML parsing need the `scraper` extra) |
| `python scripts/eval/baseline.py run --agent saga` | Pinned eval suite; `compare` for a paired delta table |
| `python scripts/eval/evaluate.py` | Single eval runs (perplexity, retrieval, quiz) |

Each `grimoire-*` command is also `python -m <module>`. The scripts in `scripts/` are run directly;
their layout is in [scripts/README.md](https://github.com/BasLinders/grimoire/blob/main/scripts/README.md).

Optional extras: `ui`, `scraper`, `scraper-ocr`, `encoder` (MiniLM / MPNet / reranker), `quantize`
(torchao), `stats` (scipy for the math tool), `dev`.

## Deployment

### Docker

One CPU-only image for both apps:

```bash
docker compose up --build
# training/eval: http://localhost:7860
# chat:          http://localhost:7861
```

Mount `data/`, `checkpoints/` and `agents.json` from the host (as `docker-compose.yml` does) so
they survive rebuilds. For CUDA, see the comments at the top of the `Dockerfile`. More:
[inference setup guide](https://baslinders.github.io/grimoire/setup-inference/).

### GGUF (llama.cpp)

```bash
python scripts/export/export_gguf.py \
    --checkpoint checkpoints/saga/step_0000300.pt \
    --output models/grimoire-f16.gguf --vocab data/tokenizer/bpe.json
llama-quantize models/grimoire-f16.gguf models/grimoire-q4km.gguf Q4_K_M
llama-cli -m models/grimoire-q4km.gguf -p "You are a D&D assistant." -n 256
```

GQA checkpoints match llama.cpp's `llama` architecture. MLA checkpoints don't export yet.

## Development

```bash
pip install -e ".[dev]"
pytest
```

CI runs on Linux. On Windows, some tests fail locally on temp-file permissions (roadmap E5).

- **Pull requests:** conventional titles (`feat(scope): ...`), checked by CI. A user-visible change
  adds a fragment in `changes/` (see
  [changes/README.md](https://github.com/BasLinders/grimoire/blob/main/changes/README.md)). Every
  PR updates the [roadmap](https://baslinders.github.io/grimoire/roadmap/).
- **Docs:** the [documentation site](https://baslinders.github.io/grimoire/) is built from
  `docs/`, this README, the changelog and the docstrings, with Zensical. Every PR builds it and
  fails on broken links and on docstrings the API reference can't parse; `main` publishes it. Preview
  locally with `pip install -e ".[docs]"` and `zensical serve`. A new page needs a line in the
  `nav` of `mkdocs.yml`. Docs and docstrings use American English.
- **Model changes** are measured with the pinned eval suite against production's baseline file in
  `evals/baselines/`.
- **More docs:** [training setup](https://baslinders.github.io/grimoire/setup-training/),
  [inference setup](https://baslinders.github.io/grimoire/setup-inference/),
  [useful commands](https://baslinders.github.io/grimoire/useful_commands/),
  [known bugs](https://baslinders.github.io/grimoire/known_bugs/), and the design notes and
  superseded plans on the [documentation site](https://baslinders.github.io/grimoire/).

## References

Technical references for the components are in [architecture](https://baslinders.github.io/grimoire/architecture/#references).

- Granville, V. (2026). *LLMs Without Deep Neural Networks — New Architecture, Benefits & Case Study*. BondingAI.io.
- Granville, V. (2026). *No-Blackbox, Secure, Efficient AI and XLLM Solutions*. MLT.

## License

This repository is not licensed for use, modification, or distribution. All rights reserved.
