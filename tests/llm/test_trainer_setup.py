"""Tests for Trainer construction: weighted sampling, LR schedule, AMP dtype, compile mode."""

import tempfile
from unittest.mock import patch

import numpy as np
import pytest
import torch

from grimoire_ai.llm.data.dataset import TokenizedDataset
from grimoire_ai.llm.model.transformer import GrimoireTransformer
from grimoire_ai.llm.training.trainer import Trainer
from grimoire_ai.llm.training.trainer_setup import _select_amp_dtype
from tests.llm._trainer_helpers import (
    _make_trainer,
    _tiny_config,
    _write_corpus,
)


# ---------------------------------------------------------------------------
# Weighted sampling
# ---------------------------------------------------------------------------

def test_weighted_sampling_uses_weighted_sampler() -> None:
    """Supplying sample_weights must install a WeightedRandomSampler and train."""
    from torch.utils.data import WeightedRandomSampler
    with tempfile.TemporaryDirectory() as tmp:
        cfg = _tiny_config()
        model = GrimoireTransformer(cfg)
        corpus_path = _write_corpus(500, cfg.vocab_size, tmp)
        dataset = TokenizedDataset(corpus_path, seq_len=cfg.max_seq_len, stride=cfg.max_seq_len)
        weights = np.linspace(0.1, 2.0, num=len(dataset))   # arbitrary positive weights
        trainer = Trainer(
            model=model,
            train_dataset=dataset,
            total_steps=3,
            warmup_steps=1,
            peak_lr=1e-3,
            batch_size=2,
            accumulate_steps=1,
            log_every=999,
            save_every=999,
            checkpoint_dir=tmp,
            device="cpu",
            sample_weights=weights,
        )
        assert isinstance(trainer._loader.sampler, WeightedRandomSampler)
        trainer.train()  # must not raise


def test_weighted_sampling_length_mismatch_raises() -> None:
    """Weights whose length differs from the dataset must raise ValueError."""
    with tempfile.TemporaryDirectory() as tmp:
        cfg = _tiny_config()
        model = GrimoireTransformer(cfg)
        corpus_path = _write_corpus(500, cfg.vocab_size, tmp)
        dataset = TokenizedDataset(corpus_path, seq_len=cfg.max_seq_len, stride=cfg.max_seq_len)
        with pytest.raises(ValueError):
            Trainer(
                model=model,
                train_dataset=dataset,
                total_steps=2,
                checkpoint_dir=tmp,
                device="cpu",
                sample_weights=[1.0, 2.0, 3.0],   # wrong length
            )


# ---------------------------------------------------------------------------
# LR schedule shape
# ---------------------------------------------------------------------------

def test_lr_schedule_warmup_and_decay() -> None:
    """LR should rise during warmup and then decrease after peak."""
    cfg = _tiny_config()
    total_steps  = 100
    warmup_steps = 10

    with tempfile.TemporaryDirectory() as tmp:
        corpus_path = _write_corpus(2000, cfg.vocab_size, tmp)
        dataset = TokenizedDataset(corpus_path, seq_len=cfg.max_seq_len, stride=cfg.max_seq_len)
        model = GrimoireTransformer(cfg)
        trainer = Trainer(
            model=model,
            train_dataset=dataset,
            total_steps=total_steps,
            warmup_steps=warmup_steps,
            batch_size=2,
            accumulate_steps=1,
            log_every=999,
            save_every=999,
            checkpoint_dir=tmp,
            device="cpu",
        )
        # Step the scheduler manually — must call optimizer.step() first per PyTorch convention.
        sched = trainer._scheduler
        opt   = trainer._optimizer
        lrs: list[float] = []
        for _ in range(total_steps + 1):
            opt.step()
            sched.step()
            lrs.append(sched.get_last_lr()[0])

    peak_lr = max(lrs)
    lr_at_warmup_end = lrs[warmup_steps - 1]
    lr_at_end        = lrs[-1]

    # LR must have increased to (near) peak during warmup.
    assert lr_at_warmup_end >= lrs[0], "LR should rise during warmup."
    # LR at the end of training must be below peak.
    assert lr_at_end < peak_lr, "LR should decay after the warmup peak."
    # Minimum LR should be approximately 10% of peak.
    assert lr_at_end < peak_lr * 0.2, "LR should decay significantly by the end."


# ---------------------------------------------------------------------------
# AMP dtype selection (docs/history/speed_optimization.md item #2)
#
# _select_amp_dtype is a pure function of (use_amp, torch.cuda.is_bf16_supported())
# so its branches are tested directly, without needing real CUDA hardware --
# unlike full end-to-end AMP behaviour, which genuinely does need a GPU to
# exercise (Trainer(device="cuda") calls model.to("cuda"), which raises with
# no GPU present).
# ---------------------------------------------------------------------------

class TestSelectAmpDtype:
    def test_amp_off_never_queries_cuda(self) -> None:
        """use_amp=False must short-circuit before touching torch.cuda at
        all -- this is the path every CPU/MPS Trainer takes, and must stay
        safe to call with no GPU present."""
        with patch("torch.cuda.is_bf16_supported", side_effect=AssertionError("must not be called")):
            dtype, grad_scaler_enabled = _select_amp_dtype(use_amp=False)
        assert dtype == torch.float16
        assert grad_scaler_enabled is False

    def test_amp_on_with_bf16_support_disables_grad_scaler(self) -> None:
        with patch("torch.cuda.is_bf16_supported", return_value=True):
            dtype, grad_scaler_enabled = _select_amp_dtype(use_amp=True)
        assert dtype == torch.bfloat16
        assert grad_scaler_enabled is False

    def test_amp_on_without_bf16_support_falls_back_to_fp16_with_grad_scaler(self) -> None:
        """Pre-Ampere GPUs: the original fp16 + GradScaler path, unchanged."""
        with patch("torch.cuda.is_bf16_supported", return_value=False):
            dtype, grad_scaler_enabled = _select_amp_dtype(use_amp=True)
        assert dtype == torch.float16
        assert grad_scaler_enabled is True

    def test_cpu_trainer_wires_up_the_disabled_fp16_default(self) -> None:
        """A real Trainer(device="cpu") must actually call _select_amp_dtype
        and store its result -- confirms the wiring, not just the pure
        function in isolation."""
        with tempfile.TemporaryDirectory() as tmp:
            trainer, _ = _make_trainer(tmp, total_steps=1)
        assert trainer._use_amp is False
        assert trainer._amp_dtype == torch.float16
        assert trainer._grad_scaler_enabled is False
        assert trainer._scaler.is_enabled() is False


# ---------------------------------------------------------------------------
# compile_mode (docs/history/speed_optimization.md item #3)
#
# torch.compile only ever engages when device == "cuda" (see Trainer.__init__),
# so compile_mode has no observable effect on CPU beyond being stored --
# there is no way to exercise the actual compiled-forward-pass behaviour
# without real CUDA hardware. These tests confirm the plumbing: the value
# passed in is what ends up on the instance, and it stays inert off CUDA.
# ---------------------------------------------------------------------------

class TestCompileMode:
    def test_defaults_to_none(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            trainer, _ = _make_trainer(tmp, total_steps=1)
        assert trainer.compile_mode is None

    def test_custom_mode_is_stored_but_inert_on_cpu(self) -> None:
        cfg = _tiny_config()
        model = GrimoireTransformer(cfg)
        with tempfile.TemporaryDirectory() as tmp:
            corpus_path = _write_corpus(500, cfg.vocab_size, tmp)
            dataset = TokenizedDataset(corpus_path, seq_len=cfg.max_seq_len, stride=cfg.max_seq_len)
            trainer = Trainer(
                model=model,
                train_dataset=dataset,
                total_steps=1,
                batch_size=2,
                log_every=2,
                save_every=2,
                checkpoint_dir=tmp,
                device="cpu",
                compile_mode="max-autotune",
            )
        assert trainer.compile_mode == "max-autotune"
        # torch.compile is CUDA-only in Trainer -- on CPU the forward handle
        # must stay the raw, uncompiled module regardless of compile_mode.
        assert trainer._forward_model is trainer.model
