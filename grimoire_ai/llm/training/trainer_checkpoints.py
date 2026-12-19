"""Checkpoint persistence for ``Trainer``: periodic saves, pruning, SWA, resume.

``CheckpointMixin`` is mixed into ``Trainer`` and works on the attributes
``Trainer.__init__`` sets up: ``model``, ``config``, ``device``,
``checkpoint_dir``, ``total_steps``, ``_optimizer``, ``_scheduler``,
``_scaler``, ``_use_amp``, ``_step``, ``_last_saved_step``,
``_last_avg_loss``, ``_keep_last_n_checkpoints``, ``_model_state_dict_fn``,
``_on_save``, ``_swa_model`` and ``_swa_n``.
"""

import time

import torch

from grimoire_ai.llm.training.checkpoint import (
    load_checkpoint,
    resize_checkpoint_vocab,
    resize_optimizer_vocab_state,
    save_checkpoint,
)


class CheckpointMixin:
    """Save / prune / SWA / resume methods shared into ``Trainer``."""

    def _save_checkpoint_now(self, t_start: float) -> None:
        """Write a checkpoint at the current step and fire the on_save callback.

        Shared by the periodic save_every check and the unconditional final
        save in train(), so both produce identical files/log lines and both
        update _last_saved_step to avoid a redundant duplicate write.
        """
        elapsed_total = time.time() - t_start
        ckpt_path = self.checkpoint_dir / f"step_{self._step:07d}.pt"
        save_checkpoint(
            path=str(ckpt_path),
            model=self.model,
            optimizer=self._optimizer,
            scheduler=self._scheduler,
            step=self._step,
            config_dict=self.config.to_dict(),
            train_loss=self._last_avg_loss,
            scaler=self._scaler if self._use_amp else None,
            model_state_dict=self._model_state_dict_fn() if self._model_state_dict_fn else None,
        )
        self._last_saved_step = self._step
        print(f"  -> checkpoint saved: {ckpt_path}")
        self._prune_old_checkpoints()
        if self._on_save is not None:
            self._on_save(self._step, elapsed_total)

    def _prune_old_checkpoints(self) -> None:
        """Delete step checkpoints beyond the last N, if keep_last_n_checkpoints is set.

        ``step_{step:07d}.pt`` filenames are fixed-width zero-padded, so a
        plain lexicographic sort of the glob already matches step order --
        no need to parse the step number out. No-op when
        keep_last_n_checkpoints is None (the default) or the count hasn't
        exceeded it yet.
        """
        if self._keep_last_n_checkpoints is None:
            return
        step_ckpts = sorted(self.checkpoint_dir.glob("step_*.pt"))
        excess = len(step_ckpts) - self._keep_last_n_checkpoints
        if excess <= 0:
            return
        for old_ckpt in step_ckpts[:excess]:
            old_ckpt.unlink()

    # ------------------------------------------------------------------
    # Stochastic Weight Averaging
    # ------------------------------------------------------------------

    def _update_swa(self) -> None:
        """Fold the current model weights into the running SWA average.

        The ``AveragedModel`` is created lazily on the first call so that no
        extra memory is reserved when SWA is disabled or never reached (e.g.
        when early stopping fires before ``swa_start``).
        """
        from torch.optim.swa_utils import AveragedModel
        if self._swa_model is None:
            self._swa_model = AveragedModel(self.model)
        else:
            self._swa_model.update_parameters(self.model)
        self._swa_n += 1

    def _finalize_swa(self) -> None:
        """Write the averaged SWA weights to ``{checkpoint_dir}/swa.pt``.

        No-op (with a note) when no snapshots were collected, which happens if
        the run ended before ``swa_start`` — e.g. early stopping triggered
        first.
        """
        if self._swa_model is None:
            print("  -> SWA: no snapshots collected (run ended before swa_start); nothing saved.")
            return
        swa_path = self.checkpoint_dir / "swa.pt"
        swa_inner = self._swa_model.module
        swa_sd_fn = self._model_state_dict_fn and getattr(swa_inner, "merged_state_dict", None)
        save_checkpoint(
            path=str(swa_path),
            model=swa_inner,
            optimizer=self._optimizer,
            scheduler=self._scheduler,
            step=self._step,
            config_dict=self.config.to_dict(),
            train_loss=self._last_avg_loss,
            scaler=self._scaler if self._use_amp else None,
            model_state_dict=swa_sd_fn() if swa_sd_fn else None,
        )
        print(f"  -> SWA: averaged {self._swa_n} snapshot(s) saved to {swa_path}")

    # ------------------------------------------------------------------
    # Resume helper
    # ------------------------------------------------------------------

    def _load_resume(self, path: str) -> None:
        """Restore model, optimizer, scaler, and step from a checkpoint.

        If ``self.model`` was built with a larger ``vocab_size`` than the
        checkpoint (e.g. after ``BytePairEncoder.extend()``), the
        checkpoint's embedding/output_head weight and the optimizer's
        momentum buffers for that parameter are grown to match before
        loading — see ``resize_checkpoint_vocab`` and
        ``resize_optimizer_vocab_state``.  A *smaller* vocab_size is
        rejected with ``ValueError`` rather than silently truncating
        learned rows.

        Args:
            path: Path to a checkpoint ``.pt`` file produced by
                ``save_checkpoint``.

        Raises:
            ValueError: If ``self.model``'s vocab_size is smaller than the
                checkpoint's.
        """
        print(f"Resuming from checkpoint: {path}")
        ckpt = load_checkpoint(path)

        new_vocab_size = self.model.config.vocab_size
        ckpt_cfg = ckpt.get("config")
        ckpt_vocab_size = ckpt_cfg.get("vocab_size") if isinstance(ckpt_cfg, dict) else None
        vocab_size_changed = ckpt_vocab_size is not None and new_vocab_size != ckpt_vocab_size
        if vocab_size_changed:
            print(f"  Vocabulary size changed ({ckpt_vocab_size:,} -> "
                  f"{new_vocab_size:,}); resizing checkpoint embeddings ...")
            ckpt = resize_checkpoint_vocab(ckpt, new_vocab_size)

        self.model.load_state_dict(ckpt["model"])
        self._optimizer.load_state_dict(ckpt["optimizer"])
        if vocab_size_changed:
            # AdamW's restored momentum buffers still have the checkpoint's
            # old (smaller) row count; pad them with zeros for the newly
            # added vocabulary ids before any optimizer.step() runs.
            resize_optimizer_vocab_state(
                self._optimizer, self.model.embedding.weight, new_vocab_size
            )
        # Checkpoints are always loaded with map_location="cpu"; move optimizer
        # state tensors (momentum, variance buffers) to the training device so
        # AdamW doesn't mix CPU state with CUDA parameters on the first step.
        for state in self._optimizer.state.values():
            for k, v in state.items():
                if isinstance(v, torch.Tensor):
                    state[k] = v.to(self.device)
        if ckpt.get("scaler") is not None and self._use_amp:
            self._scaler.load_state_dict(ckpt["scaler"])

        self._step = ckpt["step"]
        if "scheduler" in ckpt:
            self._scheduler.load_state_dict(ckpt["scheduler"])
        else:
            # Legacy checkpoints without scheduler state: replay steps to
            # approximate the correct LR (less accurate but better than nothing).
            for _ in range(self._step):
                self._scheduler.step()

        print(f"  Resumed at step {self._step} / {self.total_steps}")
