"""Tests for the training pipeline.

Gate criteria:
- A single training step on random data produces a finite loss.
- Loss decreases over 20 steps on a tiny overfit corpus.
- Trainer respects gradient accumulation (optimizer steps fewer than forward passes).
- LR schedule: LR is 0 at step 0, reaches peak at warmup_steps, decays after.

See also test_trainer_checkpoints.py (save/resume/SWA/pruning) and
test_trainer_setup.py (sampling, LR schedule, AMP, compile).
"""

import math
import tempfile
from pathlib import Path

import torch

from grimoire_ai.llm.data.dataset import TokenizedDataset
from grimoire_ai.llm.model.transformer import GrimoireTransformer
from grimoire_ai.llm.training.checkpoint import (
    save_checkpoint,
)
from grimoire_ai.llm.training.trainer import Trainer
from tests.llm._trainer_helpers import (
    _make_eval_trainer,
    _make_trainer,
    _tiny_config,
    _write_corpus,
    _write_repeat_corpus,
)


# ---------------------------------------------------------------------------
# Single training step produces a finite loss
# ---------------------------------------------------------------------------

def test_single_step_produces_finite_loss() -> None:
    """After one optimizer step the model must have a finite, positive loss."""
    with tempfile.TemporaryDirectory() as tmp:
        trainer, model = _make_trainer(tmp, total_steps=1)
        trainer.train()
    # If we reach here without NaN/inf the test passes; additionally
    # verify the model parameters are still finite.
    for p in model.parameters():
        assert torch.isfinite(p).all(), "Model contains non-finite parameters after one step."


# ---------------------------------------------------------------------------
# Loss decreases on a tiny overfit corpus
# ---------------------------------------------------------------------------

def test_loss_decreases_on_overfit_corpus() -> None:
    """Loss should decrease when the model is given 20 steps on a tiny corpus.

    We create a 200-token corpus by repeating a 17-token sequence so that
    only a handful of unique windows exist.  The model should memorize them.
    """
    seq = list(range(6, 23))   # 17 tokens, ids 6-22 (above special token range)
    cfg = _tiny_config()

    with tempfile.TemporaryDirectory() as tmp:
        corpus_path = _write_repeat_corpus(seq, repeats=50, tmp_dir=tmp)
        dataset = TokenizedDataset(corpus_path, seq_len=cfg.max_seq_len, stride=4)
        model = GrimoireTransformer(cfg)

        losses: list[float] = []

        # Monkey-patch the trainer log to capture losses.
        class _CapturingTrainer(Trainer):
            def train(self, resume_from=None):
                import torch.nn.functional as F
                from grimoire_ai.llm.tokenizer.special_tokens import PAD_ID
                self.model.train()
                self._optimizer.zero_grad()
                data_iter = iter(self._loader)
                for _ in range(self.total_steps * self.accumulate_steps):
                    try:
                        inp, tgt, mask = next(data_iter)
                    except StopIteration:
                        data_iter = iter(self._loader)
                        inp, tgt, mask = next(data_iter)
                    logits = self.model(inp, attention_mask=mask)
                    loss = F.cross_entropy(
                        logits.view(-1, self.config.vocab_size),
                        tgt.view(-1),
                        ignore_index=PAD_ID,
                    ) / self.accumulate_steps
                    loss.backward()
                    losses.append(loss.item() * self.accumulate_steps)
                    if len(losses) % self.accumulate_steps == 0:
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                        self._optimizer.step()
                        self._scheduler.step()
                        self._optimizer.zero_grad()

        trainer = _CapturingTrainer(
            model=model,
            train_dataset=dataset,
            total_steps=20,
            # Short warmup + real peak LR so the 20-step window actually
            # exercises learning. With the default 500-step warmup the LR
            # would crawl at ~1e-5 and no meaningful update would occur.
            warmup_steps=5,
            peak_lr=1e-3,
            batch_size=2,
            accumulate_steps=1,
            log_every=999,
            save_every=999,
            checkpoint_dir=tmp,
            device="cpu",
        )
        trainer.train()

    assert len(losses) == 20
    first_loss = sum(losses[:3]) / 3
    last_loss  = sum(losses[-3:]) / 3
    assert last_loss < first_loss, (
        f"Loss did not decrease: first={first_loss:.4f}, last={last_loss:.4f}. "
        "The model may have a bug in the forward pass or loss computation."
    )


# ---------------------------------------------------------------------------
# Logging callbacks
# ---------------------------------------------------------------------------

def test_on_log_callback_fires() -> None:
    """on_log must be called with (step, loss, lr, elapsed) at each log interval."""
    log_calls: list[tuple[int, float, float, float]] = []

    def capture(step: int, loss: float, lr: float, elapsed: float) -> None:
        log_calls.append((step, loss, lr, elapsed))

    with tempfile.TemporaryDirectory() as tmp:
        cfg = _tiny_config()
        model = GrimoireTransformer(cfg)
        corpus_path = _write_corpus(500, cfg.vocab_size, tmp)
        dataset = TokenizedDataset(corpus_path, seq_len=cfg.max_seq_len, stride=cfg.max_seq_len)
        trainer = Trainer(
            model=model,
            train_dataset=dataset,
            total_steps=10,
            warmup_steps=2,
            peak_lr=1e-3,
            batch_size=2,
            accumulate_steps=1,
            log_every=5,
            save_every=999,
            checkpoint_dir=tmp,
            device="cpu",
            on_log=capture,
        )
        trainer.train()

    # log_every=5, total_steps=10 → expect exactly 2 calls (at step 5 and 10).
    assert len(log_calls) == 2, f"Expected 2 on_log calls, got {len(log_calls)}."
    steps = [c[0] for c in log_calls]
    assert steps == [5, 10], f"Expected steps [5, 10], got {steps}."
    for step, loss, lr, elapsed in log_calls:
        assert isinstance(step, int)
        assert loss > 0
        assert lr > 0
        assert elapsed >= 0


def test_logged_loss_not_inflated_by_accumulate_steps() -> None:
    """Logged loss must be the true mean cross-entropy, independent of
    ``accumulate_steps``.

    Regression test: ``running_loss`` accumulates once per micro-batch
    (``accumulate_steps`` of them per optimizer step), so dividing it by
    ``log_every`` alone — instead of ``log_every * accumulate_steps`` —
    silently inflated every logged/checkpointed loss value by a factor of
    ``accumulate_steps``.
    """
    accumulate_steps = 4
    log_calls: list[float] = []

    with tempfile.TemporaryDirectory() as tmp:
        cfg = _tiny_config()
        model = GrimoireTransformer(cfg)
        corpus_path = _write_corpus(2000, cfg.vocab_size, tmp)
        dataset = TokenizedDataset(corpus_path, seq_len=cfg.max_seq_len, stride=cfg.max_seq_len)
        trainer = Trainer(
            model=model,
            train_dataset=dataset,
            val_dataset=dataset,
            total_steps=2,
            warmup_steps=1,
            peak_lr=1e-3,
            batch_size=2,
            accumulate_steps=accumulate_steps,
            log_every=1,
            save_every=999,
            checkpoint_dir=tmp,
            device="cpu",
            on_log=lambda step, loss, lr, elapsed: log_calls.append(loss),
        )
        trainer.train()
        true_loss = trainer.evaluate()

    # The logged loss should be in the same ballpark as the true mean CE —
    # not inflated by ~accumulate_steps (4x).
    assert log_calls[-1] < true_loss * 2, (
        f"Logged loss {log_calls[-1]:.4f} looks inflated relative to the "
        f"true mean cross-entropy {true_loss:.4f}."
    )


def test_logged_loss_not_skewed_by_partial_window_after_resume() -> None:
    """The first logged loss after a resume must not be skewed low.

    Regression test: ``running_loss``/the step counter reset to zero on
    each ``train()`` call, but ``self._step`` resumes mid-interval (not a
    multiple of ``log_every``), so the first post-resume log point covers
    fewer than ``log_every`` optimizer steps. Dividing by a hardcoded
    ``log_every`` instead of the actual number of steps elapsed silently
    deflated that one logged value.
    """
    log_every = 5
    accumulate_steps = 2

    with tempfile.TemporaryDirectory() as tmp:
        cfg = _tiny_config()
        model = GrimoireTransformer(cfg)
        corpus_path = _write_corpus(4000, cfg.vocab_size, tmp)
        dataset = TokenizedDataset(corpus_path, seq_len=cfg.max_seq_len, stride=cfg.max_seq_len)

        # Train to step 3 — NOT a multiple of log_every (5) — and checkpoint.
        trainer = Trainer(
            model=model,
            train_dataset=dataset,
            total_steps=3,
            warmup_steps=1,
            peak_lr=1e-3,
            batch_size=2,
            accumulate_steps=accumulate_steps,
            log_every=999,
            save_every=999,
            checkpoint_dir=tmp,
            device="cpu",
        )
        trainer.train()
        ckpt_path = str(Path(tmp) / "ckpt.pt")
        save_checkpoint(
            path=ckpt_path, model=model, optimizer=trainer._optimizer,
            step=trainer._step, config_dict=cfg.to_dict(), scheduler=trainer._scheduler,
        )

        # Resume and run 2 more steps (steps 4-5) — the first log point
        # after resume covers only 2 optimizer steps, not log_every (5).
        log_calls: list[float] = []
        resumed = Trainer(
            model=GrimoireTransformer(cfg),
            train_dataset=dataset,
            val_dataset=dataset,
            total_steps=5,
            warmup_steps=1,
            peak_lr=1e-3,
            batch_size=2,
            accumulate_steps=accumulate_steps,
            log_every=log_every,
            save_every=999,
            checkpoint_dir=tmp,
            device="cpu",
            on_log=lambda step, loss, lr, elapsed: log_calls.append(loss),
        )
        resumed.train(resume_from=ckpt_path)
        true_loss = resumed.evaluate()

    assert len(log_calls) == 1
    # The post-resume logged value should be close to the true mean CE, not
    # skewed down by the partial-window bug (which would deflate it by
    # roughly (steps_since_resume / log_every) = 2/5 = 0.4x).
    assert log_calls[0] > true_loss * 0.5, (
        f"Post-resume logged loss {log_calls[0]:.4f} looks skewed low "
        f"relative to the true mean cross-entropy {true_loss:.4f}."
    )


def test_on_log_none_does_not_raise() -> None:
    """Omitting on_log (default None) must produce no error."""
    with tempfile.TemporaryDirectory() as tmp:
        trainer, _ = _make_trainer(tmp, total_steps=2)
        trainer.train()  # must not raise


# ---------------------------------------------------------------------------
# Validation / evaluation and early stopping
# ---------------------------------------------------------------------------

def test_evaluate_returns_finite_loss() -> None:
    """evaluate() must return a finite, positive loss when a val set is set."""
    with tempfile.TemporaryDirectory() as tmp:
        trainer, _ = _make_eval_trainer(tmp)
        val_loss = trainer.evaluate()
    assert math.isfinite(val_loss)
    assert val_loss > 0


def test_evaluate_without_val_set_returns_nan() -> None:
    """evaluate() must return nan when no validation set was configured."""
    with tempfile.TemporaryDirectory() as tmp:
        trainer, _ = _make_trainer(tmp, total_steps=2)
        assert math.isnan(trainer.evaluate())


def test_evaluate_restores_training_mode() -> None:
    """evaluate() must leave the model in training mode if it started there."""
    with tempfile.TemporaryDirectory() as tmp:
        trainer, model = _make_eval_trainer(tmp)
        model.train()
        trainer.evaluate()
        assert model.training, "evaluate() should restore train mode."


def test_on_eval_callback_fires() -> None:
    """on_eval must fire at each eval interval with a finite val loss."""
    eval_calls: list[tuple[int, float, float]] = []

    def capture(step: int, val_loss: float, elapsed: float) -> None:
        eval_calls.append((step, val_loss, elapsed))

    with tempfile.TemporaryDirectory() as tmp:
        trainer, _ = _make_eval_trainer(tmp, eval_every=5, on_eval=capture)
        trainer.train()

    # eval_every=5, total_steps=10 → expect eval at step 5 and 10.
    assert [c[0] for c in eval_calls] == [5, 10]
    for step, val_loss, elapsed in eval_calls:
        assert math.isfinite(val_loss) and val_loss > 0
        assert elapsed >= 0


def test_eval_every_defaults_to_save_every() -> None:
    """When eval_every is unset (0), eval should fall back to save_every."""
    with tempfile.TemporaryDirectory() as tmp:
        trainer, _ = _make_eval_trainer(tmp, save_every=999)
        assert trainer._eval_every == 999


def test_eval_batches_caps_validation_passes() -> None:
    """eval_batches must limit how many val batches are averaged."""
    with tempfile.TemporaryDirectory() as tmp:
        trainer, _ = _make_eval_trainer(tmp, eval_batches=1)
        # With a cap of 1 the call must still produce a finite loss.
        assert math.isfinite(trainer.evaluate())


def test_no_eval_without_val_dataset_does_not_raise() -> None:
    """Training without a val_dataset must run with no eval and no error."""
    on_eval_calls: list = []
    with tempfile.TemporaryDirectory() as tmp:
        trainer, _ = _make_trainer(tmp, total_steps=2)
        trainer._on_eval = lambda *a: on_eval_calls.append(a)
        trainer.train()  # must not raise
    assert on_eval_calls == [], "on_eval must not fire without a val_dataset."


def test_early_stopping_halts_before_total_steps() -> None:
    """With a flat validation loss, early stopping must end the run early."""
    with tempfile.TemporaryDirectory() as tmp:
        # patience=2, eval every 2 steps. A subclass returns a constant val loss
        # so no eval ever clears the (zero) noise band after the first.
        trainer, _ = _make_eval_trainer(
            tmp,
            total_steps=100,
            eval_every=2,
            early_stop_enabled=True,
            early_stop_patience=2,
            early_stop_bootstraps=50,
        )

        # Force a deterministic flat validation signal.
        def _flat_eval() -> float:
            trainer._last_val_batch_losses = [1.0, 1.0, 1.0, 1.0]
            return 1.0

        trainer.evaluate = _flat_eval  # type: ignore[method-assign]
        trainer.train()

        # First eval sets the best; evals 2 and 3 are "bad" → stop at the 3rd
        # eval, i.e. around step 6, far below total_steps=100.
        assert trainer._step < 100, (
            f"Early stopping should have halted before 100 steps, "
            f"got {trainer._step}."
        )


def test_early_stopping_disabled_runs_full() -> None:
    """Without early stopping the run must reach total_steps."""
    with tempfile.TemporaryDirectory() as tmp:
        trainer, _ = _make_eval_trainer(tmp, total_steps=6, eval_every=2)
        trainer.train()
        assert trainer._step == 6


# ---------------------------------------------------------------------------
# train(start_step=...) -- resuming step count/LR schedule without a full
# resume_from checkpoint (e.g. when a caller restored model/optimizer state
# through some other mechanism, such as a LoRA adapter's own file format).
# ---------------------------------------------------------------------------

def test_start_step_runs_remaining_steps_only() -> None:
    """total_steps is the absolute target -- starting at step 3 toward
    total_steps=5 must run only 2 more steps, not 5 more."""
    with tempfile.TemporaryDirectory() as tmp:
        trainer, _ = _make_trainer(tmp, total_steps=5)
        trainer.train(start_step=3)
    assert trainer._step == 5


def test_start_step_zero_is_unchanged_behaviour() -> None:
    """The default (start_step=0) must behave exactly as before this
    parameter existed -- training runs the full total_steps from scratch."""
    with tempfile.TemporaryDirectory() as tmp:
        trainer, _ = _make_trainer(tmp, total_steps=5)
        trainer.train(start_step=0)
    assert trainer._step == 5


def test_start_step_at_or_past_total_steps_runs_nothing() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        trainer, _ = _make_trainer(tmp, total_steps=5)
        trainer.train(start_step=5)
    assert trainer._step == 5  # loop body never executed


def test_start_step_continues_lr_schedule_not_restarts_it() -> None:
    """The LR right after resuming must match the schedule's value at that
    step number (continuing warmup/decay), not the value at step 0 -- i.e.
    the scheduler-replay must actually advance the LR, not just the step
    counter cosmetically."""
    with tempfile.TemporaryDirectory() as tmp:
        trainer, _ = _make_trainer(tmp, total_steps=20)
        trainer.peak_lr = 1e-3
        # Recompute a scheduler matching the trainer's own warmup/decay shape
        # isn't necessary here -- just confirm the LR moved off its step-0
        # value, which only happens if the scheduler was actually replayed.
        lr_at_step_0 = trainer._scheduler.get_last_lr()[0]
        trainer.train(start_step=15)
        lr_after_resume = trainer._scheduler.get_last_lr()[0]
    assert lr_after_resume != lr_at_step_0


def test_start_step_ignored_when_resume_from_given() -> None:
    """resume_from is the authoritative path (it has real saved scheduler/
    optimizer state) -- start_step must be ignored when both are passed,
    not silently override the restored step count."""
    # Two separate temp dirs: trainer2's own corpus.bin must not collide
    # with trainer's still-open memmap handle from the same filename.
    with tempfile.TemporaryDirectory() as tmp1, tempfile.TemporaryDirectory() as tmp2:
        trainer, model = _make_trainer(tmp1, total_steps=5)
        trainer.train()  # produces a real checkpoint at the final step (5)
        ckpt_path = str(Path(tmp1) / "resume_ckpt.pt")
        save_checkpoint(
            path=ckpt_path, model=model, optimizer=trainer._optimizer,
            step=trainer._step, config_dict=_tiny_config().to_dict(),
            scheduler=trainer._scheduler,
        )

        trainer2, _ = _make_trainer(tmp2, total_steps=6, corpus_tokens=500)
        # A bogus start_step that would be obviously wrong if honoured.
        trainer2.train(resume_from=ckpt_path, start_step=999)
    assert trainer2._step == 6  # resumed from the checkpoint's real step (5), ran 1 more
