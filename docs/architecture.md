# Architecture

Component reference for Grimoire. The [README](https://baslinders.github.io/grimoire/) has the overview; this page has the
detail. What's planned or in progress lives in the [roadmap](roadmap.md).

## Retrieval today

Grimoire has two retrieval paths, and which one runs depends on how the engine is built:

| Built by | Default retrieval |
|---|---|
| `AgentRegistry.build_engine(...)` (Python API, `scripts/eval/baseline.py`, agent routing) | Lexical by default: Jaccard on stemmed 4-grams over the agent's `corpus_dirs` (filtered by `corpus_include`); with `"retrieval": {"backend": "fts5"}`, BM25 over SQLite FTS5 (opt-in, thresholds not yet fitted); then CRAG filtering and corrective retry as `agents.json` sets them. **Saga has no corpus at the moment** and answers from its weights: its lexical retrieval measured worse than none (12.0% against 20.8% quiz pass rate, 2026-12-27); see [retrieval_fts5.md](retrieval_fts5.md) for the replacement |
| `grimoire-chat --corpus-dir ...` and the chat UI | Semantic: the model's own embeddings (`--encoder model`), or MiniLM / MPNet with the `encoder` extra, or `lexical` |

The design goal is that the model's own embeddings do retrieval, so one model serves both halves.
They aren't yet good enough to replace the lexical path for Saga, and Saga's persistent semantic
index covers only part of the corpus (roadmap A4).

The retrieval router compares the top score with a threshold. Above it, the passage goes into the
prompt; below it, the model answers from its weights. For in-domain questions that path is where
most hallucinations come from; see [hallucination_plan.md](hallucination_plan.md).

## Components

| Component | Role |
|---|---|
| **BPE Tokenizer** | Byte-level Byte-Pair Encoding; default vocab 16 384; lossless round-trip for any Unicode; opt-in `extend()` grows an existing vocabulary with new merges while preserving every existing token id, so old checkpoints stay loadable |
| **Corpus Scrapers** | `ingest()` dispatcher (web / PDF / DOCX / Markdown / OCR); dedicated scrapers for Wikipedia, Wikibooks, Gutenberg (curated lists, plus a catalog-CSV-based bulk variant that filters Gutenberg's official bulk feed locally rather than scraping search pages), GitHub D&D repos, Fandom wikis, Open5e, 5etools, Internet Archive Dragon/Dungeon magazines, and Stack Exchange RPG (official data dump, not live scraping) |
| **Near-Duplicate Dedup** | MinHash + LSH near-duplicate removal; word 5-gram shingling, SHA-1 hashing, union-find clustering, longest-kept policy |
| **Source-Based Sample Weighting** | `--weight-pattern GLOB:WEIGHT` on `grimoire-preprocess` tags documents by filename glob; `scripts/finetune/build_source_weights.py` (or the Pre-train tab's "Build sample weights from tags" button) turns those into a per-window `sample_weights.npy` consumed by `Trainer`'s `WeightedRandomSampler` — upweight domain-specific content, downweight bulk filler, without touching `corpus.bin` itself |
| **Heuristic Quality Filter** | `grimoire_ai/llm/data/quality_filter.py` — dependency-free, Gopher/C4-style document screening (char/word minimums, alpha ratio, symbol-junk ratio, mean word length, short-line ratio for nav-menu detection, 3-gram repetition); opt-in `--quality-filter` on `grimoire-preprocess` with an optional report |
| **EntiGraph Entity Recombination** | `scripts/finetune/generate_open5e_entigraph.py` synthesizes training text by connecting entities from Open5e's structured API data, rather than general-purpose LLM rephrasing (evaluated and ruled out — model-collapse risk) |
| **Corpus Engine** | Ingests text, indexes stemmed 4-gram multi-tokens, retrieves top-k passages by Jaccard similarity. Saga's retrieval as `AgentRegistry` builds it, filtered by `corpus_include`, cached per file set to `{corpus_dir}/.cache/lexical-<hash>.pkl` |
| **FTS5 Corpus** | `FtsCorpus`: paragraph passages up to 1,200 characters, each led by its heading, in an SQLite FTS5 table (Porter stemming), ranked by BM25 with the heading weighted 5×. On disk, cached per file set to `{corpus_dir}/.cache/fts-<hash>.sqlite`; opt-in per agent with `retrieval.backend` |
| **Semantic Retriever** | Chunks documents into passages, embeds each with the model's own representations (or MiniLM / MPNet with the `encoder` extra), and ranks by cosine similarity. Default in the CLI and chat UI; not yet what `AgentRegistry.build_engine` uses for Saga (see [Retrieval today](#retrieval-today)) |
| **Persistent RAG Index** | Chunk embeddings pre-computed once and cached as a numpy memmap (optional FAISS `IndexFlatIP` for larger corpora), with MD5-hash staleness checks against source files and checkpoint — replaces per-session recomputation; "Build/Rebuild index" button in the Corpus tab |
| **Cross-Encoder Reranker** | Second-stage rescoring of a widened first-stage candidate pool via a cross-encoder (`ms-marco-TinyBERT-L-2-v2` or `ms-marco-MiniLM-L-12-v2`, `sentence-transformers`) before the final top-k slice; opt-in, off by default |
| **CRAG Corrective Filter** | `CragFilter` classifies retrieved passages Correct / Ambiguous / Incorrect against two confidence thresholds, demoting (not dropping) Ambiguous passages; optional `corrective_retry` issues one widened local re-query when nothing clears the confidence bar; layers on top of, not in place of, the retrieval router below; wired in for Saga |
| **Retrieval Router** | Compares the top retrieval score against a configurable threshold; routes to grounded or pure-chat generation per query |
| **GrimoireTransformer** | Scratch-built decoder-only transformer (25 M / 85 M / 250 M params); RoPE, SwiGLU, RMSNorm, weight-tied output head; `embed()` for sentence embeddings; gradient checkpointing support |
| **Attention: GQA / MLA** | `TransformerConfig.attention_type` selects Grouped Query Attention (default) or Multi-Head Latent Attention — MLA compresses K/V into a shared low-rank latent with decoupled RoPE, ~45% smaller KV-cache at ~0.3% val-loss cost; old checkpoints without the setting default to GQA transparently |
| **Multi-Token Prediction (MTP)** | Optional auxiliary prediction heads (`TransformerConfig.n_predict`, default `0`) predict several future tokens during pretraining to improve sample efficiency; excluded from `val_loss` on purpose so MTP-on/off runs stay comparable |
| **RETRO-style Chunked Cross-Attention** | Optional cross-attention sublayers (`TransformerConfig.retro_layers`) let the model attend directly to retrieved neighbor chunks inside the transformer, instead of only via prompt concatenation; trained with a neighbor-augmented dataset that pairs precomputed neighbor ids with training windows |
| **Training Pipeline** | AdamW + cosine-warmup LR, bf16/fp16 AMP (bf16 preferred on Ampere+), Flash Attention (SDPA), `torch.compile`, gradient accumulation, gradient checkpointing, SWA, bootstrap early stopping, difficulty- or source-weighted sampling, scattered-block or weight-stratified validation split |
| **Instruction Fine-tuning** | `ConversationDataset` on `{user, assistant, context?}` JSONL; response-only loss masking |
| **LoRA / Adapter Fine-Tuning** | Rank-decomposition adapters fused into frozen attention projections (both GQA and MLA target sets); ~0.5% of parameters trained; each domain persona becomes a 2–5 MB `.lora` file, hot-swappable without reloading the base model; separate contrastive-embedding LoRA path for retrieval quality (`embed_tune.py`) |
| **Inference Engine** | PromptBuilder (corpus → prompt), KV-cache autoregressive sampler with adaptive entropy temperature, `respond()`, `chat()`, `chat_stream()`, `embed()`, `build_semantic_corpus()`; optional int8 quantization |
| **Constrained Decoding** | Opt-in logit-masking guards: a stat-block constraint restricting tokens after a recognized field label to well-formed continuations, and a repetition-loop guard that hard-bans the token that would extend an established exact repeat cycle (catches exact repeats only, not templated loops with varying content) |
| **Scoped kNN-LM (experimental)** | Interpolates the model's next-token distribution with a nearest-neighbor distribution built from the retrieved passages, through a sampler logit hook (`InferenceEngine(knn_lm=...)`); gate fitted with `scripts/eval/fit_knn_gate.py`; off by default, go/no-go pending (roadmap C1). Design: [KNN_LM.md](KNN_LM.md) |
| **KV-Cache** | Caches K/V projections: O(n²) → O(1) per generation step; sliding-window truncation at `max_seq_len` |
| **int8 Quantization** | `InferenceEngine(quantize=True)` replaces all Linear layers with dynamic int8 equivalents; ~4× smaller, faster on CPU; uses `torchao` when available, falls back to `torch.ao` |
| **GGUF Export** | Binary GGUF v3 writer + CLI export a GQA checkpoint for llama.cpp deployment, optional Q4_K_M quantization; MLA checkpoints aren't supported yet (`NotImplementedError` — llama.cpp's tensor/metadata conventions for that architecture weren't verifiable without a real binary to test against) |
| **Conversation State** | `ConversationState` packs rolling history newest-first within the token budget, then fills remaining space with corpus context |
| **Evaluation Harness** | Perplexity / BPC on held-out corpus, retrieval hit-rate over a fixed query set, keyword-recall + best-matching-window token-F1 Q&A quiz (searches all contiguous response windows against the reference, excludes question-shared vocabulary); `run_eval()` harness writes timestamped JSON to `data/eval/`; CLI at `scripts/eval/evaluate.py` |
| **Pinned Eval Suite** | `scripts/eval/baseline.py run` measures an agent as `agents.json` builds it (greedy and multi-seed sampled quiz, retrieval) and writes a baseline file to `evals/baselines/` with checkpoint hash and provenance; `compare` gives a paired bootstrap / exact McNemar delta table against production. Design: [eval_baseline.md](eval_baseline.md) |
| **Math Tool** | `MathTool` detects arithmetic in queries, evaluates safely via pure-`ast` visitor (no `eval()`), injects result as context; resolves `<TOOL:python>…</TOOL>` tags from fine-tuned models; stdlib functions (factorial, exp, comb, hypot, trig, …) + scipy stats (norm_cdf, binom_pmf, t_ppf, …) with graceful fallback; `--math-tool` CLI flag; checkbox in the chat UI |
| **Training/Eval UI** | Gradio app: Preprocess (BPE training, `--extend-vocab`, weight-pattern tagging), Pre-train (attention-type + MLA dimension fields, size presets, gradient checkpointing, `torch.compile` mode, Chinchilla-optimal step suggestion from corpus size, sample-weight building), Fine-tune (LoRA rank/alpha/targets, step suggestion from dataset example count), Scale (Chinchilla calculator), Evaluate, Ingest, Corpus (pre-build/rebuild semantic index) tabs |
| **Chat UI** | Separate Gradio app: scrolling `gr.Chatbot` transcript, pinned input, agent selector or manual checkpoint loading, int8 toggle, adaptive temperature, retrieval controls (including reranker + CRAG threshold sliders, repetition-loop guard), math tool, dataset builder for saving exchanges as fine-tune pairs |
| **Agent Registry** | `AgentRegistry` reads `agents.json`; `build_engine(key, quantize=)` returns a ready `InferenceEngine` with corpus (and, where configured, CRAG filtering) auto-loaded |
| **Agent Routing** | `AgentRouter` scores each query against every registered agent's corpus and dispatches automatically when the top score clears a threshold; `MultiAgentEngine` hot-swaps the active LoRA adapter and corpus per turn (sub-second vs. minutes for a full model reload) behind one shared `InferenceEngine` |
| **Saga Corpus** | `scripts/corpus/build_saga_corpus.py` builds a minimal SRD + math-reference seed; the corpus actually in use has grown far beyond that seed via the scrapers above (Gutenberg, Stack Exchange RPG, Forgotten Realms wiki, official rulebooks/adventures, Wikipedia/Wikibooks) plus MinHash dedup and source-based weighting — see [history/expansion_PLAN.md](history/expansion_PLAN.md) for current scale and composition |
| **Saga Fine-tune Dataset** | Multiple JSONL sets in `scripts/finetune/data/` (D&D rules/math Q&A, math-tool-call examples, general conversation) plus `scripts/finetune/build_finetune_data_from_qa.py` to derive fine-tune examples from the cleaned Q&A corpus data; the production checkpoint in `agents.json` is fine-tuned on the latter, not the seed dataset alone |
| **Integration Tests** | End-to-end: BPE train → corpus build → model pretrain → checkpoint → engine load → multi-turn `chat()` |

## Transformer

Decoder-only, with four changes from the GPT-2 baseline:

| Technique | Replaces | Benefit |
|---|---|---|
| **RMSNorm** | LayerNorm | Removes mean-centering; marginally faster, equally stable |
| **RoPE** | Learned positional embeddings | Encodes relative position via rotation; zero extra parameters |
| **SwiGLU** | GELU feed-forward | Gated activation; consistently outperforms GELU at equal parameter budget |
| **Grouped Query Attention** | Multi-head attention | `n_kv_heads=2` vs `n_heads=8`; 4× smaller KV cache at inference |

**Multi-Head Latent Attention (MLA)** is an opt-in alternative (`TransformerConfig.attention_type="mla"`)
that compresses K/V into a shared low-rank latent with decoupled RoPE: about 45% smaller KV cache
at about 0.3% validation-loss cost. That matters here because retrieved passages lengthen every
prompt. No shipped checkpoint or size preset uses it, MLA checkpoints can't be exported to GGUF
yet, and checkpoints saved before `attention_type` existed load as GQA.

Two more opt-in training-time additions, both off by default so unset configs reproduce earlier
behavior exactly: **multi-token prediction** (`n_predict` auxiliary heads, excluded from
`val_loss` so runs with and without it stay comparable) and **RETRO-style chunked
cross-attention** (`retro_layers`, letting chosen blocks attend to retrieved neighbor chunks).

### Size presets

All share `vocab_size=16384`, `max_seq_len=1024` and GQA attention. The tied embedding table is
about 8.4M parameters, a third of `small-25M`.

| Preset | d_model | n_layers | n_heads | n_kv_heads | d_ff | Params | fp32 size |
|---|---|---|---|---|---|---|---|
| **small-25M** | 512 | 6 | 8 | 2 | 1408 | ~25 M | ~100 MB |
| **medium-85M** | 768 | 12 | 12 | 3 | 2048 | ~85 M | ~340 MB |
| **large-250M** | 1024 | 20 | 16 | 4 | 2816 | ~250 M | ~1 GB |

`InferenceEngine(quantize=True)` shrinks the fp32 size about 4× (int8 Linear layers).

### Training

AdamW with linear warmup and cosine decay to 0.1× peak; Flash Attention (SDPA), `torch.compile`,
`cudnn.benchmark`, non-blocking transfers, bf16/fp16 AMP (bf16 on Ampere and newer), gradient
accumulation, gradient checkpointing (about half the VRAM at about 20% speed cost), stochastic
weight averaging, bootstrap-confidence early stopping, difficulty- or source-weighted sampling.
`torch.compile`, `cudnn.benchmark` and AMP are CUDA-only; on Apple Silicon (MPS) training runs on
the GPU without them.

## References

- Zhang, B. & Sennrich, R. (2019). *Root Mean Square Layer Normalization*. NeurIPS.
- Su, J. et al. (2021). *RoFormer: Enhanced Transformer with Rotary Position Embedding*. arXiv.
- Shazeer, N. (2020). *GLU Variants Improve Transformer*. arXiv.
- Ainslie, J. et al. (2023). *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints*. EMNLP.
- DeepSeek-AI (2024). *DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model*. arXiv:2405.04434. (MLA)
- Borgeaud, S. et al. (2022). *Improving Language Models by Retrieving from Trillions of Tokens*. ICML. (RETRO)
- Yan, S.-Q. et al. (2024). *Corrective Retrieval Augmented Generation*. arXiv:2401.15884. (CRAG)
- Khandelwal, U. et al. (2020). *Generalization through Memorization: Nearest Neighbor Language Models*. ICLR. (kNN-LM)
- Loshchilov, I. & Hutter, F. (2019). *Decoupled Weight Decay Regularization*. ICLR.
