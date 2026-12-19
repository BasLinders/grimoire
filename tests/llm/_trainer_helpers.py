"""Shared fixtures for the Trainer test modules (tiny CPU model + corpus)."""

from pathlib import Path

import numpy as np

from grimoire_ai.llm.data.dataset import TokenizedDataset
from grimoire_ai.llm.model.config import TransformerConfig
from grimoire_ai.llm.model.transformer import GrimoireTransformer
from grimoire_ai.llm.training.trainer import Trainer


def _tiny_config() -> TransformerConfig:
    """Minimal config for fast CPU tests."""
    return TransformerConfig(
        vocab_size=64,
        d_model=32,
        n_layers=2,
        n_heads=2,
        n_kv_heads=1,
        d_ff=64,
        max_seq_len=16,
        dropout=0.0,
    )


def _write_corpus(n_tokens: int, vocab_size: int, tmp_dir: str) -> str:
    """Write a random corpus of ``n_tokens`` tokens to a binary file."""
    path = str(Path(tmp_dir) / "corpus.bin")
    tokens = np.random.randint(6, vocab_size, size=n_tokens, dtype=np.int32)
    fp = np.memmap(path, dtype=np.int32, mode="w+", shape=(n_tokens,))
    fp[:] = tokens
    fp.flush()
    del fp
    return path


def _write_repeat_corpus(seq: list[int], repeats: int, tmp_dir: str) -> str:
    """Write a corpus that is the same short sequence repeated many times."""
    path = str(Path(tmp_dir) / "corpus.bin")
    tokens = np.array(seq * repeats, dtype=np.int32)
    fp = np.memmap(path, dtype=np.int32, mode="w+", shape=(len(tokens),))
    fp[:] = tokens
    fp.flush()
    del fp
    return path


def _make_trainer(
    tmp_dir: str,
    total_steps: int = 5,
    accumulate_steps: int = 1,
    corpus_tokens: int = 500,
) -> tuple[Trainer, GrimoireTransformer]:
    cfg = _tiny_config()
    model = GrimoireTransformer(cfg)
    corpus_path = _write_corpus(corpus_tokens, cfg.vocab_size, tmp_dir)
    dataset = TokenizedDataset(corpus_path, seq_len=cfg.max_seq_len, stride=cfg.max_seq_len)
    trainer = Trainer(
        model=model,
        train_dataset=dataset,
        total_steps=total_steps,
        batch_size=2,
        accumulate_steps=accumulate_steps,
        log_every=total_steps + 1,   # suppress logging during tests
        save_every=total_steps + 1,  # suppress checkpointing during tests
        checkpoint_dir=tmp_dir,
        device="cpu",
    )
    return trainer, model


def _make_eval_trainer(tmp: str, **overrides):
    """Build a tiny CPU trainer with a validation set for eval tests."""
    cfg = _tiny_config()
    model = GrimoireTransformer(cfg)
    corpus_path = _write_corpus(500, cfg.vocab_size, tmp)
    train_ds = TokenizedDataset(corpus_path, seq_len=cfg.max_seq_len, stride=cfg.max_seq_len)
    val_ds = TokenizedDataset(corpus_path, seq_len=cfg.max_seq_len, stride=cfg.max_seq_len)
    kwargs = dict(
        model=model,
        train_dataset=train_ds,
        val_dataset=val_ds,
        total_steps=10,
        warmup_steps=2,
        peak_lr=1e-3,
        batch_size=2,
        accumulate_steps=1,
        log_every=999,
        save_every=999,
        checkpoint_dir=tmp,
        device="cpu",
    )
    kwargs.update(overrides)
    return Trainer(**kwargs), model
