# Setting Up Training

This guide takes you from a fresh clone to a chat-ready checkpoint: install, build a corpus,
pre-train, fine-tune, check the result. Running the model afterwards is covered in
[setup-inference.md](setup-inference.md).

No checkpoint ships with the repository, so every setup starts here.

---

## Prerequisites

| Requirement | Minimum | Recommended |
|---|---|---|
| Python | 3.10 | A version PyTorch publishes CUDA wheels for, if you train on an NVIDIA GPU |
| RAM | 8 GB | 16 GB |
| GPU | none (CPU works) | NVIDIA GPU with 4 GB+ VRAM, or Apple Silicon (M1 or later) |

CPU-only always works, on any OS. There are two GPU paths: NVIDIA CUDA (Windows and Linux) and
Apple's Metal backend, MPS (macOS on Apple Silicon). Every script picks the device the same way:
CUDA if available, then MPS, then CPU.

---

## 1. Install

### CPU only

```bash
git clone https://github.com/BasLinders/grimoire.git
cd grimoire
pip install -e ".[dev]"
```

On Linux, the default PyPI `torch` wheel bundles CUDA libraries (several GB). For a CPU-only
machine, install the CPU wheel first:
`pip install torch --index-url https://download.pytorch.org/whl/cpu`.

### NVIDIA GPU (CUDA, Windows or Linux)

Install a CUDA build of PyTorch **before** the package. Pick the index URL that matches your
driver from the selector on [pytorch.org](https://pytorch.org/get-started/locally/); for example,
CUDA 12.4:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -e ".[dev]"
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

If `pip` reports `Could not find a version that satisfies the requirement torch`, or
`torch.cuda.is_available()` prints `False`, your Python is probably newer than the newest
CUDA wheel. pip then fails, or silently installs a CPU-only build. Use a virtual environment
with a supported Python instead of changing your system Python:

```bash
python3.13 -m venv .venv-cuda           # Windows: py -3.13 -m venv .venv-cuda
source .venv-cuda/bin/activate          # Windows (Git Bash): source .venv-cuda/Scripts/activate
                                        # Windows (PowerShell): .venv-cuda\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -e ".[dev]"
```

Commands run inside the venv use the GPU with no extra flags. `deactivate` leaves it; deleting
the directory removes it. Keep CPU and CUDA builds in separate environments: running
`pip uninstall torch` to switch between them can leave a broken `torch` package that imports
but fails on `import torch.nn`. Reinstalling `torch` over it fixes that.

### Apple Silicon (MPS)

The standard PyPI wheel includes MPS:

```bash
git clone https://github.com/BasLinders/grimoire.git
cd grimoire
pip install -e ".[dev]"
python -c "import torch; print(torch.backends.mps.is_available())"   # True
```

Mixed precision (bf16/fp16 autocast) and `torch.compile` are CUDA-only in this codebase. MPS
trains in fp32 on the GPU: slower than CUDA, faster than CPU. Docker on macOS can't reach the
GPU (no Metal passthrough), so run natively for MPS.

### Optional extras

| Extra | Install | For |
|---|---|---|
| `ui` | `pip install -e ".[ui]"` | The training/eval app (`grimoire-ui`) and the chat app |
| `scraper` | `pip install -e ".[scraper]"` | Ingesting web pages, PDF, DOCX; the scrapers in `scripts/scrape/` |
| `scraper-ocr` | `pip install -e ".[scraper-ocr]"` | Image OCR (also needs the Tesseract binary) |
| `encoder` | `pip install -e ".[encoder]"` | MiniLM / MPNet encoders and cross-encoder rerankers |

The training app uses whatever PyTorch build is installed in the environment that launches it.
To train on the GPU from the UI, install `.[ui]` in your CUDA environment and launch it from
there. The Pre-train and Fine-tune tabs then pick CUDA (or MPS) automatically; the Evaluate tab
has a **Device** dropdown. The log shows which device is in use: `Training on CUDA | …` /
`Training on MPS | …` / `Training on CPU | …`.

---

## 2. Build a corpus

Pre-training reads plain `.txt` files. Get them in one of two ways.

### Option A: the Saga seed corpus

```bash
python scripts/corpus/build_saga_corpus.py
```

This downloads the D&D 5e SRD (CC-BY 4.0) from GitHub, keeps its rules sections, writes one
`srd_*.txt` file per section (24 at the time of writing) and copies four hand-written
probability and encounter-math references into `data/corpus/saga/`.

The seed corpus is enough to run the whole pipeline, but it is far smaller than the corpus the
production model was trained on (about 470M tokens). How that corpus is rebuilt is in
[Reproducing the production model](#reproducing-the-production-model) below.

### Option B: your own sources

In the training app (`grimoire-ui`, **Ingest** tab), paste a URL, upload a file or point at a
directory, choose a cleaning level (minimal / standard / thorough) and click
**Start ingestion**. Or from the command line:

```bash
# Web page (a raw Markdown URL is detected automatically)
python -m grimoire_ai.corpus.ingest --source https://example.com/rules --output data/raw/

# Local file: PDF, DOCX, Markdown or plain text
python -m grimoire_ai.corpus.ingest --source rules.pdf --output data/raw/

# A directory, recursively, with a cleaning level
python -m grimoire_ai.corpus.ingest --source sources/ --output data/raw/ --recursive --cleaning thorough
```

| Source | Needs | Notes |
|---|---|---|
| Web page (HTML) | `scraper` extra | Navigation, header and footer boilerplate stripped |
| Raw Markdown URL | `scraper` extra | Detected by `.md` extension or a `text/plain` response |
| PDF | `scraper` extra | Page-by-page text extraction |
| Word (`.docx`) | `scraper` extra | Paragraph extraction |
| Markdown file | nothing | Syntax stripped |
| Plain text | nothing | Used as is |
| Image | `scraper-ocr` extra + Tesseract | Always uses `thorough` cleaning |

---

## 3. Tokenize the corpus

The trainer reads a memory-mapped binary of token ids. `grimoire-preprocess` writes it:

```bash
grimoire-preprocess \
    --input  data/corpus/saga/ \
    --output data/processed/corpus.bin \
    --vocab  data/tokenizer/bpe.json
```

- If `--vocab` doesn't exist, a byte-level BPE vocabulary (`--vocab-size`, default 16,384) is
  trained first, on a random sample of up to 500 files (`--bpe-sample`, 0 = all), and saved
  there. If it exists, it is loaded as is.
- Every `.txt` file under each `--input` (recursively, sorted by path) is encoded and
  appended with an end-of-document token. `--input` can be repeated to combine directories.
- The output is a flat `int32` array. The command prints a per-file and a total token count.

The tokenizer and the model belong together: a checkpoint only works with the vocabulary it was
trained on.

Optional flags:

| Flag | Does |
|---|---|
| `--quality-filter` | Drops near-empty, garbled, navigation-only and degenerate-repetition documents |
| `--quality-report PATH` | Writes one JSON line per dropped document, with the reasons |
| `--dedup` / `--dedup-threshold 0.8` | Drops near-duplicate documents (MinHash + LSH) |
| `--extend-vocab` | Grows an existing vocabulary to `--vocab-size` without changing existing ids (see [§8](#when-to-retrain-the-tokenizer)) |
| `--weight-pattern GLOB:WEIGHT` | Tags files with a sampling weight (next section) |

To preview what `--quality-filter` would drop without writing anything:
`python scripts/corpus/score_corpus_quality.py --corpus-dir data/corpus/saga/`.

### Source weighting (optional)

When the corpus mixes domain text with bulk filler (rules text next to public-domain novels,
say), you can make training sample the files at different rates instead of uniformly. Tag files
by name while tokenizing:

```bash
grimoire-preprocess \
    --input  data/corpus/saga/ \
    --output data/processed/corpus.bin \
    --vocab  data/tokenizer/bpe.json \
    --weight-pattern "gutenberg_*:0.5" \
    --weight-pattern "srd_*:1.75" \
    --weight-pattern "*:1"
```

Patterns are `fnmatch` globs on the file name, checked in order; the first match wins and an
unmatched file gets 1.0. `corpus.bin` itself doesn't change; two sidecars are written next to it,
`corpus.bin.doc_end_offsets.npy` and `corpus.bin.doc_weights.npy`.

Turn them into the per-window array the trainer uses:

```bash
python scripts/finetune/build_source_weights.py \
    --corpus    data/processed/corpus.bin \
    --seq-len   1024 --stride 512 \
    --val-split 0.01 \
    --output    data/processed/sample_weights.npy
```

and set `"sample_weights_path"` in the training config (next section) to that file. The array
has one entry per training window, so it must be built for exactly the windows training will
use:

- `--seq-len` must equal the model's `max_seq_len` (1024 by default). Training uses a stride of
  `seq_len / 2`; with `--val-split` set, `--stride` is ignored and that stride is used.
- `--val-split` must equal the config's `val_split` (leave it out when that is 0).
- `--val-stratified` must be passed here if and only if it is passed to `grimoire-train`.
- Rebuild it after any change to the corpus, the weight patterns or these settings.

A mismatch stops training with `sample_weights has N entries but the training dataset has M
windows`. The Pre-train tab's **Build sample weights from tags** button builds the array from the
tab's own settings, so they can't drift apart.

**Stratified validation.** By default the validation split is a random scatter of blocks across
the corpus, which can miss a small tier entirely. `--val-stratified` (on both commands; the
**Stratify validation by weight tags** checkbox in the Pre-train tab) holds out `val_split` of
each weight tier separately, whole documents at a time. It requires the weight sidecars, and it is
what makes per-tier validation loss ([§4](#check-a-pre-trained-checkpoint)) possible.

---

## 4. Pre-train

Pre-training teaches the model language from raw text. It does **not** teach it to answer
questions; fine-tuning ([§5](#5-fine-tune)) does that.

```bash
grimoire-train --config my_config.json
```

| Flag | Default | Description |
|---|---|---|
| `--config` | none | JSON config file (below). Without it, every default applies |
| `--corpus` | config's `corpus_path`, else `data/processed/corpus.bin` | Tokenized corpus; overrides the config |
| `--resume` | config's `resume_from` | Checkpoint to continue from ([§6](#6-checkpoints-and-resuming)) |
| `--val-stratified` | off | Stratify the validation split by weight tier |
| `--gradient-checkpointing` | off | Less VRAM, about 20% slower |
| `--compile-mode` | `torch.compile` default | `max-autotune` etc.; CUDA only |

`grimoire-train` is `python -m grimoire_ai.llm.training.train`.

### Config file

Every key is optional; a missing key takes the default shown.

```json
{
    "corpus_path":         "data/processed/corpus.bin",
    "val_corpus_path":     null,
    "checkpoint_dir":      "checkpoints",
    "resume_from":         null,
    "sample_weights_path": null,

    "model": {
        "vocab_size":  16384,
        "d_model":     512,
        "n_layers":    6,
        "n_heads":     8,
        "n_kv_heads":  2,
        "d_ff":        1408,
        "max_seq_len": 1024,
        "dropout":     0.1,
        "rope_theta":  10000.0
    },

    "training": {
        "peak_lr":          3e-4,
        "warmup_steps":     500,
        "total_steps":      10000,
        "batch_size":       4,
        "accumulate_steps": 8,
        "log_every":        50,
        "save_every":       1000,
        "val_split":        0.0,
        "eval_every":       1000,
        "eval_batches":     50,
        "early_stop_enabled": false,
        "swa_enabled":        false
    }
}
```

- **Model size.** The `model` defaults are the `small-25M` preset. The other presets (there is no
  preset flag; copy the values):

  | Preset | `d_model` | `n_layers` | `n_heads` | `n_kv_heads` | `d_ff` |
  |---|---|---|---|---|---|
  | `small-25M` | 512 | 6 | 8 | 2 | 1408 |
  | `medium-85M` | 768 | 12 | 12 | 3 | 2048 |
  | `large-250M` | 1024 | 20 | 16 | 4 | 2816 |

  Further options (MLA attention, multi-token prediction, RETRO cross-attention) are in
  [architecture](architecture.md).
- **`vocab_size`** must match the tokenizer.
- **Batch.** Each optimizer step sees `batch_size × accumulate_steps` windows of `max_seq_len`
  tokens (32 × 1024 with the defaults). If you run out of memory, lower `batch_size` and raise
  `accumulate_steps` by the same factor, or add `--gradient-checkpointing`.
- **Steps.** Training runs for exactly `total_steps`, drawing random windows, however big the
  corpus is. Learning rate warms up linearly over `warmup_steps`, then follows a cosine curve
  down to 10% of `peak_lr` at `total_steps`. A common rule of thumb is about 20 training tokens
  per parameter. For `small-25M` that is roughly 500M tokens, about 15,000 steps at the default
  batch.
- **Validation.** `val_split` > 0 holds out that fraction of the corpus (scattered blocks, or
  per tier with `--val-stratified`) and logs a validation loss every `eval_every` steps.
  `val_corpus_path` uses a separate `.bin` instead. `early_stop_enabled` (needs validation)
  stops once validation loss stops improving beyond its bootstrap noise band for
  `early_stop_patience` (3) evaluations.
- **SWA.** `swa_enabled` averages the weights over the last 25% of steps (`swa_start_frac`
  0.75) and writes the average to `swa.pt` in `checkpoint_dir`.

On CUDA, training uses bf16 autocast where the GPU supports it (fp16 with loss scaling
otherwise) and `torch.compile`. On Windows, `torch.compile` falls back to eager mode without
Triton; that is expected.

### In the training app

`grimoire-ui` opens `http://localhost:7860`. The **Pre-train** tab has the same settings. It
fills batch size, accumulation and gradient checkpointing from the detected device. Click
**Start pre-training**; loss streams live. The **Scale** tab estimates the step count for a
model size and corpus.

### Check a pre-trained checkpoint

Validation loss alone doesn't show whether weighting worked, and it isn't comparable across
runs with different validation splits. Two scripts look closer:

```bash
# Validation loss per weight tier. Needs the weight sidecars and a checkpoint trained with
# --val-stratified; pass the same --val-split as training.
python scripts/eval/eval_per_tier.py \
    --checkpoint checkpoints/step_0010000.pt \
    --corpus data/processed/corpus.bin \
    --val-split 0.01

# Plain-text completions of fixed prompts (a pre-trained model can't chat yet)
python scripts/eval/qualitative_check.py \
    --checkpoint checkpoints/step_0010000.pt \
    --vocab data/tokenizer/bpe.json
```

In the per-tier report, the loss order should follow your weights: lowest for up-weighted
tiers, highest for down-weighted ones. In the completions, look for coherent text, domain
terminology, and no repetition loops (`does does does …`).

---

## 5. Fine-tune

Fine-tuning is a short second pass on `{user, assistant}` examples. It teaches the model to
answer after `<AST>` instead of continuing the user's text. Loss is computed on the answer tokens
only.

### Data format

JSONL, one example per line. `context` is optional; when present it goes between `<SEP>`
markers, exactly where retrieved passages go at inference:

```json
{"user": "What happens when a creature is grappled?", "assistant": "A grappled creature has its speed reduced to zero."}
{"user": "What is a cantrip?", "assistant": "A cantrip is a spell that can be cast at will without expending a spell slot.", "context": "Cantrips are simple spells that require no spell slot."}
```

`prompt` / `response` are accepted as aliases for `user` / `assistant`. Check a file before
training:

```bash
python scripts/finetune/validate_finetune_data.py \
    --data  data/finetune/examples.jsonl \
    --vocab data/tokenizer/bpe.json \
    --max-seq-len 512
```

It reports the example count, token lengths and how many examples exceed the sequence length.
An example longer than the limit keeps its beginning and loses its end, so the answer is cut
short. When the context alone fills the window, the example is skipped. Keep contexts short
enough to fit.

`scripts/finetune/data/` has small ready-made sets: `saga_v1.jsonl` (31 D&D examples, the
default), `saga_v2.jsonl` (36), `saga_dnd_math.jsonl` (29, with `<TOOL:python>` math-tool calls),
`tool_call_examples.jsonl` (15) and `general_conversations.jsonl` (64 general chat pairs). They
are enough to see fine-tuning work, not to train a useful model.

### Run it

Two commands do a full fine-tune; they differ in defaults and resume support.

**`scripts/train/finetune_saga.py`** (defaults to the Saga seed data):

```bash
python scripts/train/finetune_saga.py \
    --checkpoint checkpoints/step_0010000.pt \
    --vocab      data/tokenizer/bpe.json \
    --data       scripts/finetune/data/saga_v1.jsonl \
    --output-dir checkpoints/saga/
```

**`grimoire-finetune`** (`python -m grimoire_ai.llm.training.finetune`), which also does LoRA and
a validation split:

```bash
grimoire-finetune \
    --resume  checkpoints/step_0010000.pt \
    --data    data/finetune/examples.jsonl \
    --vocab   data/tokenizer/bpe.json \
    --output  checkpoints/finetune/
```

| | `finetune_saga.py` | `grimoire-finetune` |
|---|---|---|
| Base checkpoint | `--checkpoint` | `--resume` (despite the name, the starting checkpoint) |
| Data | `--data`, default `scripts/finetune/data/saga_v1.jsonl` | `--data`, required |
| Output | `--output-dir`, default `checkpoints/saga/` | `--output`, default `checkpoints/finetune/` |
| Steps / warmup | `--total-steps 300` / `--warmup-steps 20` | `--total-steps 500` / `--warmup-steps 10` |
| Peak LR | `--peak-lr 5e-5` | `--peak-lr 5e-5` |
| Batch × accumulation | `--batch-size 4` × `--accum-steps 4` | `--batch-size 4` × `--accumulate 4` |
| Max sequence length | `--max-seq-len 512` | `--max-seq-len 512` |
| Save / keep | every 100 steps, last 3 kept | every 100 steps, last 3 kept |
| Resume an interrupted run | `--resume step_*.pt` | not for a full fine-tune; LoRA via `--resume-lora` |
| Validation split | no | `--val-split`, `--eval-every`, `--eval-batches` |
| LoRA | no | `--lora-rank` (0 = full), `--lora-alpha 16`, `--lora-targets q_proj,v_proj` |
| Device | auto | auto, or `--device` |

`--keep-last-n-checkpoints 0` keeps every checkpoint. The final step is always saved.

**Steps scale with the data.** The defaults suit a few dozen examples. For a large set, set
`--total-steps` from the number of passes you want:
`steps ≈ epochs × examples / (batch × accumulation)`. For example, 1.5 passes over 140,000
examples at 4 × 4 is about 13,000 steps.

**LoRA.** `grimoire-finetune --lora-rank 8` freezes the base weights and trains small adapters
on `q_proj`/`v_proj`, well under 1% of the parameters. It writes `step_*.lora` adapters and a
`lora_final.lora` to `--output`, next to `step_*.pt` checkpoints with the adapter merged in. An
agent loads an adapter through `lora_path` in `agents.json`. In the training app, this is the
**Fine-tune mode** dropdown: Base (instruction fine-tune) or Agent (LoRA adapter).

In the training app, the **Fine-tune** tab takes the base checkpoint and a JSONL file from
`data/finetune/`; click **Start fine-tuning**.

### Optional: tune embeddings for retrieval

This step affects only semantic retrieval with the model's own embeddings, not generation.
Next-token training gives no reason to place passages on the same topic close together, so the
model's pooled embeddings retrieve poorly. `scripts/retrieval/embed_tune.py` trains a small LoRA
adapter with a contrastive loss to fix that:

```bash
python scripts/retrieval/embed_tune.py \
    --checkpoint checkpoints/saga/step_0000300.pt \
    --vocab      data/tokenizer/bpe.json \
    --corpus-dir data/corpus/saga/ \
    --output     checkpoints/lora/embed-saga/embed.lora
```

Give exactly one data source:

- `--corpus-dir`: any directory of `.txt` files, self-supervised (two dropout views of the same
  passage form a pair).
- `--qa-corpus-dir`: Stack Exchange-format Q&A files (`rpg_se_*.txt`), trained on real
  question-answer pairs.

Each batch takes several passages from each of a few documents (`--passages-per-doc`, default 4),
so the negatives include near-misses from the same document, not only unrelated text.
`--batch-size` (default 8) must be a multiple of `--passages-per-doc`. Other defaults:
`--total-steps 500`, `--rank 8`, `--alpha 16`, `--lr 1e-4`, `--temperature 0.05`.

The adapter changes the same attention weights generation uses, so it belongs in a separate model
instance used only for retrieval, never in the one that writes replies. Today
`scripts/eval/evaluate.py` is what uses it this way: `--encoder lora --lora <path>`. The chat app
and `grimoire-chat` don't offer it.

---

## 6. Checkpoints and resuming

Each checkpoint is a `step_NNNNNNN.pt` file in the output directory, holding the model weights,
optimizer, learning-rate scheduler and loss-scaler state, the step and the last logged loss. It
also holds the **full model configuration**, so loading needs no architecture settings. A
checkpoint is written every `save_every` steps and always at the end of a run, including after
early stopping or a stop from the UI.

To continue an interrupted pre-training run, pass the **same config** plus the checkpoint:

```bash
grimoire-train --config my_config.json --resume checkpoints/step_0005000.pt
```

Without `--config`, the default model and `total_steps` apply and checkpoints go to
`checkpoints/`. The run continues from the saved step up to `total_steps`. `total_steps` is the
target, not a number of additional steps.

---

## 7. Check that fine-tuning worked

```python
from grimoire_ai.llm.inference.engine import InferenceEngine

engine = InferenceEngine(
    checkpoint_path="checkpoints/saga/step_0000300.pt",
    tokenizer_path="data/tokenizer/bpe.json",
)
print(engine.respond("What happens when a creature is grappled?"))
```

A direct answer, not a continuation of the question, means fine-tuning took. Expect a 25M model
to get facts wrong; measuring how often is the job of the eval suite:

```bash
python scripts/eval/baseline.py run --agent saga --checkpoint checkpoints/saga/step_0000300.pt
```

It measures the checkpoint as the agent in `agents.json` would run it (generation settings,
retrieval) on the pinned quiz, and `baseline.py compare` compares two such runs question by
question. Design and options: [eval suite](eval_baseline.md).

---

## 8. Changing the corpus after training

### Resume or restart

To add text to a trained model:

1. Add the `.txt` files and re-run `grimoire-preprocess` with the same `--vocab`; the existing
   tokenizer is reused.
2. If you use source weights, rebuild `sample_weights.npy`: the window count has changed.
3. Raise `total_steps` in the config and resume from the last checkpoint:

   ```bash
   grimoire-train --config my_config.json --resume checkpoints/step_0010000.pt
   ```

   Resuming at `total_steps` trains nothing, so raise it first. The learning-rate schedule is
   recomputed for the new `total_steps`, so the rate jumps from its floor to wherever the longer
   cosine curve is at the saved step, and decays from there.

Start a fresh run (no `--resume`, a new `checkpoint_dir`) instead when:

- the existing text changed substantially (a cleanup that rewrote much of the corpus), not just
  grew; or
- you want the result comparable with a run trained from scratch on the new corpus.

The same holds for fine-tuning: new examples can be trained on from the fine-tuned checkpoint,
but a substantially different data mix is best fine-tuned from the pre-trained one.

Retrieval indexes are built from the corpus files at load time, not stored in the checkpoint, so
adding retrieval files needs no training.

### When to retrain the tokenizer

| Change | Action |
|---|---|
| More text in the same domain and script | Keep `bpe.json`; re-tokenize; resume or retrain |
| Vocabulary the tokenizer represents poorly | `--extend-vocab --vocab-size N` (larger than now): existing ids stay valid, and `--resume` grows the checkpoint's embedding to match |
| A completely new tokenizer | Delete `bpe.json`, re-tokenize, pre-train from scratch: old checkpoints are useless with it |

---

## Reproducing the production model

The steps above work at any scale. This section records how the production Saga checkpoint
(`general-expansion-v1-dehedged`, `small-25M`) was actually built, for anyone reproducing or
improving on it. These are this project's choices, not requirements.

**Corpus.** About 470M tokens in `data/corpus/saga/` (scraped sources) and
`data/corpus/saga_derived/` (synthetic text), kept in separate directories. The sources come from
the scrapers in `scripts/scrape/` (Open5e, 5etools, Project Gutenberg, RPG Stack Exchange, Fandom
wikis, Wikipedia, Wikibooks and more). Near-duplicates are removed with
`scripts/corpus/dedup_corpus.py`. Sources, sizes and the reasons behind the weights:
[corpus expansion](history/expansion_PLAN.md).

**Tokenize with weights:**

```bash
grimoire-preprocess \
    --input data/corpus/saga/ \
    --input data/corpus/saga_derived/ \
    --output data/processed/corpus.bin \
    --vocab data/tokenizer/bpe.json \
    --quality-filter \
    --quality-report data/processed/quality_report.jsonl \
    --weight-pattern "gutenberg_*:0.5" \
    --weight-pattern "wp_fantasy_*:0.5" \
    --weight-pattern "wp_math_*:1" \
    --weight-pattern "wp_dnd_*:1" \
    --weight-pattern "rpg_se_*:1" \
    --weight-pattern "fr_wiki_*:1" \
    --weight-pattern "dragon_*:1" \
    --weight-pattern "dnd_*:1" \
    --weight-pattern "synth_*:1" \
    --weight-pattern "entigraph_*:1" \
    --weight-pattern "*:1.75"

python scripts/finetune/build_source_weights.py \
    --corpus data/processed/corpus.bin \
    --seq-len 1024 --stride 512 \
    --val-split 0.01 --val-stratified \
    --output data/processed/sample_weights.npy
```

The catch-all `*:1.75` up-weights everything not listed, which is the rules and reference text.

**Pre-train** with
[`configs/train_config_general_expansion_v1.json`](https://github.com/BasLinders/grimoire/blob/main/configs/train_config_general_expansion_v1.json)
(default `small-25M` model, 15,259 steps, warmup 763, `val_split` 0.01, the weights above):

```bash
grimoire-train --config configs/train_config_general_expansion_v1.json --val-stratified
```

**Fine-tune** with `finetune_saga.py` (a full fine-tune, not LoRA) on `combined_v3_dehedged.jsonl`:
140,945 examples of RPG and general Stack Exchange Q&A (built by
`scripts/finetune/build_finetune_data_from_qa.py`, with hedging phrases removed by
`scripts/finetune/dehedge_finetune_data.py`) plus Open5e Q&A (`generate_open5e_qa.py`). It ran
13,213 steps at peak learning rate 5e-5 and otherwise the script's defaults. The fine-tune data
isn't in the repository. What it contains and how it is being replaced:
[retrieval-shaped fine-tune data](raft_data.md).

**Measure** a candidate against production with the pinned suite:
`python scripts/eval/baseline.py run --agent saga --checkpoint <candidate>`, then
`python scripts/eval/baseline.py compare evals/baselines/<candidate>.json`.
