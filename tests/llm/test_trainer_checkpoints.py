"""Tests for Trainer checkpointing: save/load, vocab-resize resume, SWA, final save, pruning."""

import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

from grimoire_ai.llm.data.dataset import TokenizedDataset
from grimoire_ai.llm.model.config import TransformerConfig
from grimoire_ai.llm.model.transformer import GrimoireTransformer
from grimoire_ai.llm.training.checkpoint import (
    load_checkpoint,
    resize_checkpoint_vocab,
    resize_optimizer_vocab_state,
    save_checkpoint,
)
from grimoire_ai.llm.training.trainer import Trainer
from tests.llm._trainer_helpers import (
    _make_trainer,
    _tiny_config,
    _write_corpus,
)


# ---------------------------------------------------------------------------
# Checkpoint save / load round-trip
# ---------------------------------------------------------------------------

def test_checkpoint_round_trip() -> None:
    """Saving then loading a checkpoint must produce identical model outputs."""
    cfg = _tiny_config()
    model = GrimoireTransformer(cfg)
    model.eval()

    input_ids = torch.randint(0, cfg.vocab_size, (1, 8))
    with torch.no_grad():
        logits_before = model(input_ids)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "ckpt.pt")
        save_checkpoint(
            path=path,
            model=model,
            optimizer=optimizer,
            step=42,
            config_dict=cfg.to_dict(),
            train_loss=1.23,
        )
        ckpt = load_checkpoint(path)

    assert ckpt["step"] == 42
    assert abs(ckpt["train_loss"] - 1.23) < 1e-6

    loaded_model = GrimoireTransformer(TransformerConfig.from_dict(ckpt["config"]))
    loaded_model.load_state_dict(ckpt["model"])
    loaded_model.eval()

    with torch.no_grad():
        logits_after = loaded_model(input_ids)

    assert torch.allclose(logits_before, logits_after, atol=1e-6), (
        "Logits changed after checkpoint save/load."
    )


def test_checkpoint_missing_file_raises() -> None:
    """Loading from a non-existent path must raise FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_checkpoint("/tmp/grimoire_no_such_checkpoint.pt")


# ---------------------------------------------------------------------------
# Vocabulary resize (resume after BPE extend())
# ---------------------------------------------------------------------------

def test_resize_checkpoint_vocab_preserves_existing_rows() -> None:
    """Old token rows must survive a vocab resize byte-for-byte."""
    cfg = _tiny_config()
    model = GrimoireTransformer(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "ckpt.pt")
        save_checkpoint(
            path=path, model=model, optimizer=optimizer,
            step=10, config_dict=cfg.to_dict(),
        )
        ckpt = load_checkpoint(path)

    old_weight = ckpt["model"]["embedding._embed.weight"].clone()
    new_vocab_size = cfg.vocab_size + 16
    resized = resize_checkpoint_vocab(ckpt, new_vocab_size)

    new_weight = resized["model"]["embedding._embed.weight"]
    assert new_weight.shape == (new_vocab_size, cfg.d_model)
    assert torch.equal(new_weight[: cfg.vocab_size], old_weight)
    assert resized["config"]["vocab_size"] == new_vocab_size
    # Tied output_head weight resized identically.
    assert torch.equal(resized["model"]["output_head.weight"], new_weight)


def test_resize_checkpoint_vocab_noop_when_unchanged() -> None:
    """Resizing to the same vocab_size must be a no-op."""
    cfg = _tiny_config()
    model = GrimoireTransformer(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "ckpt.pt")
        save_checkpoint(
            path=path, model=model, optimizer=optimizer,
            step=10, config_dict=cfg.to_dict(),
        )
        ckpt = load_checkpoint(path)

    original_weight = ckpt["model"]["embedding._embed.weight"].clone()
    resized = resize_checkpoint_vocab(ckpt, cfg.vocab_size)
    assert torch.equal(resized["model"]["embedding._embed.weight"], original_weight)


def test_resize_checkpoint_vocab_rejects_shrink() -> None:
    """Shrinking the vocabulary would discard learned rows — must raise."""
    cfg = _tiny_config()
    model = GrimoireTransformer(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "ckpt.pt")
        save_checkpoint(
            path=path, model=model, optimizer=optimizer,
            step=10, config_dict=cfg.to_dict(),
        )
        ckpt = load_checkpoint(path)

    with pytest.raises(ValueError):
        resize_checkpoint_vocab(ckpt, cfg.vocab_size - 8)


def test_resize_optimizer_vocab_state_pads_with_zeros() -> None:
    """Momentum buffers for the grown embedding gain zero-filled new rows."""
    cfg = _tiny_config()
    model = GrimoireTransformer(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    # Take one optimizer step so exp_avg/exp_avg_sq buffers actually exist.
    input_ids = torch.randint(0, cfg.vocab_size, (1, 8))
    loss = model(input_ids).sum()
    loss.backward()
    optimizer.step()

    new_vocab_size = cfg.vocab_size + 16
    old_state = optimizer.state[model.embedding.weight]
    old_exp_avg = old_state["exp_avg"].clone()

    resize_optimizer_vocab_state(optimizer, model.embedding.weight, new_vocab_size)

    new_state = optimizer.state[model.embedding.weight]
    assert new_state["exp_avg"].shape == (new_vocab_size, cfg.d_model)
    assert torch.equal(new_state["exp_avg"][: cfg.vocab_size], old_exp_avg)
    assert torch.equal(
        new_state["exp_avg"][cfg.vocab_size :],
        torch.zeros(new_vocab_size - cfg.vocab_size, cfg.d_model),
    )


def test_resize_optimizer_vocab_state_noop_without_state() -> None:
    """A parameter with no optimizer state yet (no step taken) is left alone."""
    cfg = _tiny_config()
    model = GrimoireTransformer(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    # No optimizer.step() has been called — state dict is empty.
    resize_optimizer_vocab_state(optimizer, model.embedding.weight, cfg.vocab_size + 16)
    assert model.embedding.weight not in optimizer.state or not optimizer.state[model.embedding.weight]


def test_trainer_resumes_after_vocab_growth() -> None:
    """End-to-end: resume training against a larger vocab_size than the
    checkpoint was originally trained with, as produced by extending the
    BPE vocabulary instead of retraining it from scratch."""
    old_cfg = _tiny_config()
    model = GrimoireTransformer(old_cfg)
    token_ids = np.random.randint(0, old_cfg.vocab_size, size=200).astype(np.int32)

    with tempfile.TemporaryDirectory() as tmp:
        corpus_path = Path(tmp) / "old_corpus.bin"
        token_ids.tofile(corpus_path)
        old_dataset = TokenizedDataset(corpus_path=str(corpus_path), seq_len=old_cfg.max_seq_len)

        # Use a real Trainer to produce the checkpoint, so its optimizer
        # param groups, scheduler, and momentum buffers are all populated
        # exactly as they would be in a real training run.
        old_trainer = Trainer(
            model=model,
            train_dataset=old_dataset,
            checkpoint_dir=tmp,
            peak_lr=1e-3,
            warmup_steps=1,
            total_steps=5,
            batch_size=2,
            accumulate_steps=1,
        )
        old_trainer.train()

        ckpt_path = str(Path(tmp) / "ckpt.pt")
        save_checkpoint(
            path=ckpt_path, model=model, optimizer=old_trainer._optimizer,
            step=old_trainer._step, config_dict=old_cfg.to_dict(),
            scheduler=old_trainer._scheduler,
        )

        new_cfg = TransformerConfig(
            **{**old_cfg.to_dict(), "vocab_size": old_cfg.vocab_size + 16}
        )
        new_model = GrimoireTransformer(new_cfg)
        token_ids = np.random.randint(0, new_cfg.vocab_size, size=200).astype(np.int32)
        corpus_path = Path(tmp) / "corpus.bin"
        token_ids.tofile(corpus_path)
        dataset = TokenizedDataset(corpus_path=str(corpus_path), seq_len=new_cfg.max_seq_len)

        trainer = Trainer(
            model=new_model,
            train_dataset=dataset,
            checkpoint_dir=tmp,
            peak_lr=1e-3,
            warmup_steps=1,
            total_steps=1,
            batch_size=2,
            accumulate_steps=1,
        )
        # Must not raise — old rows resized into the new embedding, old
        # optimizer momentum padded with zeros for the new ids.
        trainer.train(resume_from=ckpt_path)

    assert new_model.embedding.weight.shape[0] == new_cfg.vocab_size
    assert trainer._step == 5  # resumed step count carried over correctly


# ---------------------------------------------------------------------------
# SWA, final checkpoint, and checkpoint pruning
# ---------------------------------------------------------------------------

def test_swa_saves_averaged_checkpoint() -> None:
    """With SWA enabled, a loadable swa.pt of averaged weights must be written."""
    with tempfile.TemporaryDirectory() as tmp:
        cfg = _tiny_config()
        model = GrimoireTransformer(cfg)
        corpus_path = _write_corpus(500, cfg.vocab_size, tmp)
        dataset = TokenizedDataset(corpus_path, seq_len=cfg.max_seq_len, stride=cfg.max_seq_len)
        trainer = Trainer(
            model=model,
            train_dataset=dataset,
            total_steps=4,
            warmup_steps=1,
            peak_lr=1e-3,
            batch_size=2,
            accumulate_steps=1,
            log_every=999,
            save_every=999,
            checkpoint_dir=tmp,
            device="cpu",
            swa_enabled=True,
            swa_start_frac=0.0,   # average from the very first step
        )
        trainer.train()

        swa_path = Path(tmp) / "swa.pt"
        assert swa_path.is_file(), "SWA run should produce swa.pt."
        assert trainer._swa_n == 4, f"Expected 4 SWA snapshots, got {trainer._swa_n}."

        ckpt = load_checkpoint(str(swa_path))
        loaded = GrimoireTransformer(TransformerConfig.from_dict(ckpt["config"]))
        loaded.load_state_dict(ckpt["model"])
        loaded.eval()
        with torch.no_grad():
            logits = loaded(torch.randint(0, cfg.vocab_size, (1, 8)))
        assert torch.isfinite(logits).all(), "SWA-averaged model produced non-finite logits."


def test_swa_disabled_writes_no_file() -> None:
    """Without SWA, no swa.pt should be created."""
    with tempfile.TemporaryDirectory() as tmp:
        trainer, _ = _make_trainer(tmp, total_steps=3)
        trainer.train()
        assert not (Path(tmp) / "swa.pt").exists()


def test_final_checkpoint_saved_when_not_aligned_to_save_every() -> None:
    """A checkpoint at the true final step must exist even off a save_every boundary."""
    with tempfile.TemporaryDirectory() as tmp:
        cfg = _tiny_config()
        model = GrimoireTransformer(cfg)
        corpus_path = _write_corpus(500, cfg.vocab_size, tmp)
        dataset = TokenizedDataset(corpus_path, seq_len=cfg.max_seq_len, stride=cfg.max_seq_len)
        trainer = Trainer(
            model=model,
            train_dataset=dataset,
            total_steps=7,
            batch_size=2,
            accumulate_steps=1,
            log_every=999,
            save_every=3,  # 7 is not a multiple of 3 — periodic saves land on 3, 6 only
            checkpoint_dir=tmp,
            device="cpu",
        )
        trainer.train()

        assert (Path(tmp) / "step_0000003.pt").is_file()
        assert (Path(tmp) / "step_0000006.pt").is_file()
        assert (Path(tmp) / "step_0000007.pt").is_file(), (
            "Training stopped at step 7, off the save_every=3 boundary — "
            "the true end state must still be saved."
        )


def test_final_checkpoint_not_duplicated_when_aligned() -> None:
    """When the final step already lands on a save_every boundary, don't save it twice."""
    with tempfile.TemporaryDirectory() as tmp:
        trainer, _ = _make_trainer(tmp, total_steps=6)
        trainer.save_every = 3  # 6 is a multiple of 3 — last periodic save is the final step
        trainer.train()

        ckpts = sorted(Path(tmp).glob("step_*.pt"))
        assert [p.name for p in ckpts] == ["step_0000003.pt", "step_0000006.pt"], (
            "Expected exactly one file per save point, no duplicate at the aligned final step."
        )


def test_keep_last_n_checkpoints_prunes_older_saves() -> None:
    """Only the N most recent step checkpoints should survive when set."""
    with tempfile.TemporaryDirectory() as tmp:
        cfg = _tiny_config()
        model = GrimoireTransformer(cfg)
        corpus_path = _write_corpus(500, cfg.vocab_size, tmp)
        dataset = TokenizedDataset(corpus_path, seq_len=cfg.max_seq_len, stride=cfg.max_seq_len)
        trainer = Trainer(
            model=model,
            train_dataset=dataset,
            total_steps=9,
            batch_size=2,
            accumulate_steps=1,
            log_every=999,
            save_every=3,  # saves land on 3, 6, 9
            checkpoint_dir=tmp,
            device="cpu",
            keep_last_n_checkpoints=2,
        )
        trainer.train()

        ckpts = sorted(Path(tmp).glob("step_*.pt"))
        assert [p.name for p in ckpts] == ["step_0000006.pt", "step_0000009.pt"], (
            "Only the 2 most recent checkpoints should remain; step 3 should "
            "have been pruned once step 9 was written."
        )


def test_keep_last_n_checkpoints_none_keeps_everything() -> None:
    """The default (None) must reproduce the old unpruned behaviour exactly."""
    with tempfile.TemporaryDirectory() as tmp:
        trainer, _ = _make_trainer(tmp, total_steps=6)
        trainer.save_every = 3
        assert trainer._keep_last_n_checkpoints is None
        trainer.train()

        ckpts = sorted(Path(tmp).glob("step_*.pt"))
        assert [p.name for p in ckpts] == ["step_0000003.pt", "step_0000006.pt"]


def test_keep_last_n_checkpoints_preserves_final_step_off_boundary() -> None:
    """Pruning must never delete the true final checkpoint, even off save_every."""
    with tempfile.TemporaryDirectory() as tmp:
        cfg = _tiny_config()
        model = GrimoireTransformer(cfg)
        corpus_path = _write_corpus(500, cfg.vocab_size, tmp)
        dataset = TokenizedDataset(corpus_path, seq_len=cfg.max_seq_len, stride=cfg.max_seq_len)
        trainer = Trainer(
            model=model,
            train_dataset=dataset,
            total_steps=7,
            batch_size=2,
            accumulate_steps=1,
            log_every=999,
            save_every=3,  # periodic saves at 3, 6; final unaligned save at 7
            checkpoint_dir=tmp,
            device="cpu",
            keep_last_n_checkpoints=1,
        )
        trainer.train()

        ckpts = sorted(Path(tmp).glob("step_*.pt"))
        assert [p.name for p in ckpts] == ["step_0000007.pt"], (
            "keep_last_n_checkpoints=1 should still leave the true final "
            "step's checkpoint on disk, not an earlier periodic one."
        )
