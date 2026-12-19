"""Multi-Token Prediction auxiliary loss (docs/history/architecture_optimization.md item #2).

When ``model.config.n_predict > 0``, an auxiliary loss is added: each
of the model's ``n_predict`` extra heads predicts a token further
ahead than the primary next-token objective (head ``i`` predicts
``i + 2`` positions ahead). Targets for these extra offsets are built
from the *same* ``(input_ids, target_ids)`` pair already produced by
the dataset — no dataset changes needed — by shifting further into
``input_ids`` and padding the tail of each window with
``ignore_index=-100`` where no target that far ahead exists yet (the
last few positions of a window). Because pretraining windows overlap
(``TokenizedDataset``'s default 50% stride), the predictions lost to
this tail-masking in one window are covered as mid-window predictions
in an adjacent one.

The auxiliary loss is combined into the total training loss as
``primary_loss + mtp_loss_weight * mean(per_head_loss)`` — a small
weight (default 0.3, matching DeepSeek-V3's reported value) so the
auxiliary signal augments rather than dominates the primary objective.
``evaluate()`` deliberately does NOT include the MTP term: ``val_loss``
stays pure next-token cross-entropy so it's directly comparable across
MTP-enabled and MTP-disabled runs, and so early stopping/checkpoint
selection isn't skewed by an auxiliary term nobody is optimising for at
inference time.
"""

import torch
import torch.nn.functional as F


def _mtp_target(full_ids: torch.Tensor, offset: int, seq_len: int) -> torch.Tensor:
    """Build one Multi-Token Prediction head's targets from the token stream.

    ``full_ids`` is ``input_ids`` with the one extra real token from
    ``target_ids`` appended (length ``seq_len + 1``) — the longest run of
    genuine corpus tokens available without touching the dataset. For an
    MTP head predicting ``offset`` positions ahead (``offset >= 2``; ``1``
    is the primary head, handled separately with the existing
    ``target_ids``), position ``t``'s target is ``full_ids[t + offset]``
    when that index exists, else there is no real token that far ahead in
    this window and the position is masked with ``-100`` (ignored by
    ``cross_entropy``, identical to how padding is already handled).

    Args:
        full_ids: ``(batch, seq_len + 1)`` — ``input_ids`` with
            ``target_ids[:, -1:]`` appended.
        offset: How many positions ahead this head predicts. Must be
            ``>= 2``.
        seq_len: The window length (``input_ids.shape[1]``) — the returned
            tensor always has this length so it aligns with the head's
            logits.

    Returns:
        ``(batch, seq_len)`` integer tensor, ``-100`` past the point where
        no real target token exists yet in this window.
    """
    shifted = full_ids[:, offset:]  # (batch, seq_len + 1 - offset), possibly empty
    pad_len = seq_len - shifted.shape[1]
    if pad_len <= 0:
        return shifted[:, :seq_len]
    pad = torch.full(
        (shifted.shape[0], pad_len), -100, dtype=shifted.dtype, device=shifted.device
    )
    return torch.cat([shifted, pad], dim=1)


def mtp_auxiliary_loss(
    mtp_logits: "list[torch.Tensor]",
    input_ids: torch.Tensor,
    target_ids: torch.Tensor,
    n_predict: int,
    vocab_size: int,
) -> torch.Tensor:
    """Mean cross-entropy over the ``n_predict`` extra MTP heads.

    Head ``i`` predicts ``i + 2`` positions ahead; its targets come from
    ``_mtp_target`` over ``input_ids`` with the last real token of
    ``target_ids`` appended, so no dataset changes are needed. The caller
    weights the result (``Trainer.mtp_loss_weight``) and adds it to the
    primary next-token loss.
    """
    seq_len = input_ids.shape[1]
    full_ids = torch.cat([input_ids, target_ids[:, -1:]], dim=1)
    return sum(
        F.cross_entropy(
            mtp_logits[i].view(-1, vocab_size),
            _mtp_target(full_ids, i + 2, seq_len).view(-1),
            ignore_index=-100,
        )
        for i in range(n_predict)
    ) / n_predict
