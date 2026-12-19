"""Construction helpers for ``Trainer``: AMP dtype, torch.compile, optimizer,
LR schedule, and data loaders.

Each is a plain function of its arguments (no ``Trainer`` state), so
``Trainer.__init__`` reads as a sequence of named setup steps. See the
``trainer`` module docstring for the rationale behind each design choice.
"""

import logging
import math
from typing import Callable, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from grimoire_ai.llm.data.collator import PaddingCollator
from grimoire_ai.llm.data.neighbor_dataset import NeighborAugmentedDataset, collate_with_neighbors
from grimoire_ai.llm.device import torch_has_triton
from grimoire_ai.llm.tokenizer.special_tokens import PAD_ID


def _select_amp_dtype(use_amp: bool) -> tuple[torch.dtype, bool]:
    """Pick the AMP dtype and whether ``GradScaler`` should actually scale.

    bf16 has fp32's exponent range and never underflows, so it needs no
    loss scaling -- preferred whenever the GPU's tensor cores support it
    (Ampere+, via ``torch.cuda.is_bf16_supported()``). Older CUDA GPUs fall
    back to fp16 + ``GradScaler``, the original path (fp16's narrow
    exponent range underflows without loss scaling).

    Args:
        use_amp: Whether AMP is active at all (``device == "cuda"``). When
            ``False``, returns fp16/disabled without querying CUDA -- safe
            to call on any device, including one with no GPU at all.

    Returns:
        ``(dtype, grad_scaler_enabled)``. ``grad_scaler_enabled`` is
        ``False`` whenever ``dtype`` is bf16 or ``use_amp`` is ``False``;
        ``True`` only for the fp16-on-CUDA fallback.
    """
    if use_amp and torch.cuda.is_bf16_supported():
        return torch.bfloat16, False
    return torch.float16, use_amp


def compile_forward_model(model: torch.nn.Module, device: str, compile_mode: Optional[str]):
    """Return the handle ``Trainer`` uses for training forward passes.

    On CUDA this is ``torch.compile(model)``; everywhere else it is ``model``
    itself. Callers keep ``model`` (not the returned handle) for state dicts.

    torch.compile() traces the model graph and emits optimised CUDA
    kernels (operator fusion, reduced memory traffic).  Falls back
    silently on CPU or if compilation is unavailable.

    compile_mode (docs/history/speed_optimization.md item #3): None (default)
    uses torch.compile's default mode -- fast to warm up, the right
    choice for short runs (fine-tuning, a few hundred steps) where
    extra warmup cost may not be recouped. "max-autotune" spends much
    longer per-shape autotuning kernels in exchange for faster steady-
    state steps -- worth it for pretraining's thousands of steps at
    one fixed (batch_size, seq_len) shape, where that cost amortizes.
    Left opt-in rather than switched by default: the actual crossover
    point depends on hardware, not just step count, so this needs an
    A/B on the GPU it will actually run on before becoming a default.

    IMPORTANT: the compiled wrapper is kept as a SEPARATE handle used
    only for the forward pass.  The raw ``model`` stays in use so
    that ``state_dict()`` / ``load_state_dict()`` keys are NOT prefixed
    with ``_orig_mod.`` — otherwise checkpoints would be incompatible
    with the inference engine and with non-compiled resume runs.
    torch.compile shares the underlying parameters, so loading into the
    raw module also updates the weights the compiled handle executes.
    """
    if device != "cuda" or not hasattr(torch, "compile"):
        return model
    if hasattr(torch, "_dynamo"):
        torch._dynamo.config.suppress_errors = True
        torch._dynamo.config.verbose = False
        # ``suppress_errors`` only stops the BackendCompilerFailed
        # exception from propagating — dynamo still unconditionally
        # logs a WARNING with the full traceback for every frame it
        # falls back on.  This is expected and harmless when Triton
        # itself isn't installed (e.g. Windows), so raise the logger
        # level only in that known case — leave it untouched
        # otherwise so a *genuine* compile regression on a working
        # Triton setup still surfaces a visible warning instead of
        # silently degrading to eager.
        if not torch_has_triton():
            try:
                torch._logging.set_logs(
                    dynamo=logging.ERROR, inductor=logging.ERROR
                )
            except Exception:
                pass
    return torch.compile(model, mode=compile_mode)


def build_optimizer(model: torch.nn.Module, peak_lr: float) -> torch.optim.AdamW:
    """AdamW with weight decay on weight matrices only.

    Separate parameters into two groups:
    - weight matrices (2-D): apply weight decay
    - all others (biases, RMSNorm weights, embedding): no decay
    """
    decay_params = [
        p for name, p in model.named_parameters()
        if p.requires_grad and p.dim() >= 2
    ]
    no_decay_params = [
        p for name, p in model.named_parameters()
        if p.requires_grad and p.dim() < 2
    ]
    return torch.optim.AdamW(
        [
            {"params": decay_params,    "weight_decay": 0.1},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=peak_lr,
        betas=(0.9, 0.95),
        eps=1e-8,
    )


def build_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
    total_steps: int,
    min_ratio: float,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear warmup + cosine decay down to ``min_ratio × peak_lr``."""

    def _lr_lambda(step: int) -> float:
        """Compute the LR multiplier at a given optimizer step.

        Returns a value in [min_ratio, 1.0] where the LR at step s is
        ``peak_lr × _lr_lambda(s)``.  During warmup the multiplier
        rises linearly from 0 to 1.  After warmup it follows a cosine
        curve from 1 down to ``min_ratio``.
        """
        if step < warmup_steps:
            return step / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)


def build_weighted_sampler(
    sample_weights: Optional[Sequence[float]],
    train_dataset: Dataset,
) -> Optional[WeightedRandomSampler]:
    """Build a difficulty-weighted sampler, or ``None`` for uniform sampling.

    Args:
        sample_weights: One non-negative weight per dataset window, aligned
            to ``train_dataset`` order.  ``None`` disables weighting.
        train_dataset: The training dataset (used to validate the length).

    Returns:
        A ``WeightedRandomSampler`` over the dataset, or ``None`` when no
        weights were supplied.

    Raises:
        ValueError: If the weights length does not match the dataset, or if
            the weights are non-finite, negative, or sum to zero.
    """
    if sample_weights is None:
        return None

    w = np.asarray(list(sample_weights), dtype=np.float64)
    n = len(train_dataset)  # type: ignore[arg-type]
    if w.shape[0] != n:
        raise ValueError(
            f"sample_weights has {w.shape[0]} entries but the training "
            f"dataset has {n} windows. The weights file must be scored on "
            f"the same corpus, seq_len, stride, and split as training."
        )
    if not np.isfinite(w).all() or (w < 0).any():
        raise ValueError("sample_weights must be finite and non-negative.")
    if w.sum() <= 0:
        raise ValueError("sample_weights must not all be zero.")

    return WeightedRandomSampler(
        weights=torch.as_tensor(w, dtype=torch.double),
        num_samples=n,
        replacement=True,
    )


def build_data_loaders(
    train_dataset: Dataset,
    val_dataset: Optional[Dataset],
    *,
    batch_size: int,
    num_workers: int,
    device: str,
    sample_weights: Optional[Sequence[float]] = None,
    neighbor_ids: Optional[np.ndarray] = None,
    retro_layers=None,
) -> tuple[DataLoader, Optional[DataLoader]]:
    """Build the training loader and the (optional) validation loader.

    When ``neighbor_ids`` is given, ``train_dataset`` is wrapped in
    ``NeighborAugmentedDataset`` so each batch also carries retrieved
    neighbor ids (see the ``trainer`` module docstring's "RETRO neighbor
    retrieval" section); this requires the model to have ``retro_layers``.

    With per-window importance weights, draw windows in proportion to
    their difficulty (a WeightedRandomSampler) instead of uniformly.
    Harder windows — those a short warm-up run still predicts poorly —
    are sampled more often, focusing compute where the model has the most
    to learn.  Without weights, fall back to plain uniform shuffling.

    The validation loader is not shuffled, so the eval estimate is over a
    fixed slice of held-out data and comparable across steps.
    """
    collate_fn: Callable = PaddingCollator(pad_id=PAD_ID)
    if neighbor_ids is not None:
        if retro_layers is None:
            raise ValueError(
                "neighbor_ids was given but model.config.retro_layers is "
                "None -- the model has no Chunked Cross-Attention "
                "sublayers to consume them. Set retro_layers when "
                "building the model, or omit neighbor_ids."
            )
        train_dataset = NeighborAugmentedDataset(train_dataset, neighbor_ids)
        collate_fn = collate_with_neighbors

    sampler = build_weighted_sampler(sample_weights, train_dataset)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        collate_fn=collate_fn,
        num_workers=num_workers,
        pin_memory=(device == "cuda"),
        drop_last=True,
    )

    val_loader: Optional[DataLoader] = None
    if val_dataset is not None:
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=PaddingCollator(pad_id=PAD_ID),
            num_workers=num_workers,
            pin_memory=(device == "cuda"),
            drop_last=False,
        )
    return train_loader, val_loader
