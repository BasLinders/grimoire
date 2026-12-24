"""Self-supervised contrastive training for sentence embeddings.

The model is only ever trained with next-token-prediction loss, which gives
no pressure to place semantically similar passages near each other in the
pooled-embedding space ``GrimoireTransformer._embed_pooled`` produces. This
module adds that missing signal via in-batch contrastive learning, using the
SimCSE trick: running the *same* passage through the model twice in
``train()`` mode gives two distinct vectors purely from dropout noise — that
pair is the positive; every other passage in the batch is a free negative.
This requires no labels, no pair-mining, and no domain knowledge, so the
same recipe applies to any corpus.

Loss
----
``contrastive_loss`` is in-batch InfoNCE (a.k.a. multiple-negatives-ranking
loss): cosine-similarity logits between the two views, cross-entropy against
the identity permutation (row ``i`` should match column ``i``).

LoRA
----
``EmbedTuner`` always optimizes ``model.parameters()`` filtered to
``requires_grad=True``. Calling ``model.add_lora_adapters(...)`` before
constructing the tuner freezes the base weights and leaves only the
adapter trainable — no other change needed here. The resulting ``.lora``
file is meant to be loaded into a *separate* model instance used only for
embedding (e.g. as ``SemanticRetriever``'s ``embed_fn``), not into the
instance used for chat generation: the adapter reroutes the same
``q_proj``/``v_proj`` weights used by ``forward()``, so applying it to the
generation model would change generation output too, defeating the point
of using LoRA here.

Hard negatives
---------------
Plain random batching makes every negative "easy": two passages picked from
anywhere across a large, topically diverse corpus are almost always about
completely different things, so the loss saturates by learning only coarse
topic separation and never has to discriminate between passages that are
genuinely close (e.g. "advantage" vs "disadvantage", "long rest" vs "short
rest") — confirmed empirically on the real Saga corpus: the trained adapter
beat the untrained baseline's retrieval hit-rate but produced *worse* quiz
answers, because its retrieved context was frequently a confusable
near-miss rather than actually wrong. ``DocumentGroupedBatchSampler`` fixes
this by building every batch from a handful of documents with several
passages each, so in-batch negatives include same-document near-misses
(hard) alongside cross-document negatives (easy) — still fully
self-supervised, still no labels or domain knowledge, just a different way
of grouping the same passages into batches.

Supervised pairs
-----------------
Both ``train_step`` and ``DocumentGroupedBatchSampler`` are still
self-supervised: the "positive" is always two views of the *same* passage
(SimCSE dropout twins), so the loss only ever learns "is this the same
content", never "does this passage answer this query" — the actual
retrieval task. Hard negatives improved how well the self-supervised
adapter learned its proxy task, but did not close the gap to a dedicated
sentence encoder (MiniLM/MPNet), which are trained on millions of real
query/relevant-passage pairs.

``QAPairDataset``/``collate_qa_pairs``/``EmbedTuner.train_step_pairs`` add a
*supervised* path for when real (query, relevant-passage) pairs exist —
e.g. ``grimoire_ai.llm.data.qa_pairs.load_qa_pairs`` over a StackExchange-style
Q&A corpus. ``emb_a`` and ``emb_b`` become the question and answer
embeddings (two genuinely different inputs) instead of two dropout views of
one input; ``contrastive_loss`` itself needs no change, since it was always
just in-batch InfoNCE between two aligned batches.

Scope
-----
``PassageDataset``/``collate_passages`` tokenize corpus passages the same
way ``InferenceEngine.embed`` does (``BOS`` prefix, truncate, pad with
``PAD_ID``) so a checkpoint trained here behaves identically when consumed
through the normal inference path. Corpus *loading* (reading files, calling
``chunk_text``) stays in the CLI script — this module only tokenizes
whatever passage strings it's given, so it has no opinion on where they
came from.

The datasets, collate functions and ``DocumentGroupedBatchSampler`` live in
``embed_tune_data.py``; this module holds ``contrastive_loss`` and
``EmbedTuner``.
"""

import logging
from typing import Callable, Iterable, Optional

import torch
import torch.nn.functional as F

from grimoire_ai.llm.device import select_device, torch_has_triton
from grimoire_ai.llm.model.transformer import GrimoireTransformer

# Datasets, collators and the batch sampler moved to embed_tune_data (#222);
# re-exported so imports from this module keep working.
from grimoire_ai.llm.training.embed_tune_data import (  # noqa: F401
    DocumentGroupedBatchSampler,
    PassageDataset,
    QAPairDataset,
    collate_passages,
    collate_qa_pairs,
)


def contrastive_loss(
    emb_a: torch.Tensor,
    emb_b: torch.Tensor,
    temperature: float = 0.05,
) -> torch.Tensor:
    """In-batch InfoNCE loss between two views of the same batch of passages.

    Args:
        emb_a: First view, shape ``(batch, d_model)``. Need not be
            pre-normalized.
        emb_b: Second view, shape ``(batch, d_model)``, aligned row-for-row
            with ``emb_a`` (row ``i`` in both is the same passage).
        temperature: Softmax temperature applied to the cosine-similarity
            logits. Lower values sharpen the distribution, making the loss
            penalize near-miss negatives more harshly.

    Returns:
        Scalar cross-entropy loss. Minimized when each row's similarity to
        its matching row in the other view is the highest in that row.
    """
    emb_a = F.normalize(emb_a, dim=-1)
    emb_b = F.normalize(emb_b, dim=-1)
    sim = emb_a @ emb_b.T / temperature
    labels = torch.arange(sim.size(0), device=sim.device)
    return F.cross_entropy(sim, labels)



class EmbedTuner:
    """Runs contrastive training steps against a ``GrimoireTransformer``.

    Attributes:
        model: The model being tuned, moved to ``device``. Stays the raw,
            uncompiled module -- ``state_dict()``/``load_state_dict()`` keys
            must not carry a ``torch.compile`` wrapper prefix, since
            ``save_lora``/``load_lora`` and checkpoint round-trips read/write
            this module directly.
        device: ``"cuda"``, ``"mps"``, or ``"cpu"``.
        temperature: Forwarded to ``contrastive_loss`` on every step.
        optimizer: ``AdamW`` over the model's trainable parameters — every
            parameter with ``requires_grad=True`` at construction time. Call
            ``model.add_lora_adapters(...)`` before constructing this tuner
            to train only a LoRA adapter instead of the full model; nothing
            else needs to change.
        _use_amp: Whether fp16 automatic mixed precision is active (CUDA
            only -- same restriction as ``Trainer``, since ``GradScaler`` is
            CUDA-specific in PyTorch and MPS autocast support is immature).
        _embed_fn: Callable with ``_embed_pooled``'s signature, used by
            ``train_step``/``train_step_pairs`` instead of calling
            ``self.model._embed_pooled`` directly. On CUDA this is
            ``torch.compile(self.model._embed_pooled)`` -- compiled
            separately from ``self.model`` because ``_embed_pooled`` is a
            distinct method from ``forward``, not something a whole-module
            ``torch.compile(self.model)`` would trace.
        _scaler: ``GradScaler`` for AMP loss scaling (CUDA only; a no-op
            when ``_use_amp`` is ``False``).
    """

    def __init__(
        self,
        model: GrimoireTransformer,
        lr: float = 1e-4,
        temperature: float = 0.05,
        device: Optional[str] = None,
    ) -> None:
        """Set up the tuner and its optimizer.

        Args:
            model: A ``GrimoireTransformer`` to train in place.
            lr: AdamW learning rate.
            temperature: Forwarded to ``contrastive_loss``.
            device: ``"cuda"``, ``"mps"``, ``"cpu"``, or ``None`` (auto-detect:
                CUDA, then MPS on Apple Silicon, then CPU).
        """
        self.device = select_device(device)
        device = self.device
        self.model = model.to(device)
        self.temperature = temperature
        self.optimizer = torch.optim.AdamW(
            (p for p in self.model.parameters() if p.requires_grad), lr=lr
        )

        self._use_amp = device == "cuda"
        self._scaler = torch.amp.GradScaler("cuda", enabled=self._use_amp)

        # torch.compile() traces _embed_pooled specifically -- it is a
        # distinct method from forward() (no output-head projection, just
        # the pooled trunk representation), so it needs its own compiled
        # handle rather than reusing torch.compile(self.model). Falls back
        # silently on CPU or if compilation is unavailable, same as Trainer.
        self._embed_fn = self.model._embed_pooled
        if device == "cuda" and hasattr(torch, "compile"):
            if hasattr(torch, "_dynamo"):
                torch._dynamo.config.suppress_errors = True
                torch._dynamo.config.verbose = False
                if not torch_has_triton():
                    try:
                        torch._logging.set_logs(
                            dynamo=logging.ERROR, inductor=logging.ERROR
                        )
                    except Exception:
                        pass
            self._embed_fn = torch.compile(self.model._embed_pooled)

    def train_step(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> float:
        """Run one contrastive training step on a batch of passages.

        Embeds ``input_ids`` twice (two independent dropout masks, since the
        model is put into ``train()`` mode), computes the in-batch InfoNCE
        loss between the two views, and takes one AdamW step.

        Args:
            input_ids: Token ids, shape ``(batch, seq_len)``. ``batch`` must
                be at least 2 — with a single passage there are no negatives
                and the loss is vacuously zero, silently wasting compute.
            attention_mask: Optional padding mask, shape ``(batch, seq_len)``.

        Returns:
            The scalar loss value for this step (Python float).

        Raises:
            ValueError: If ``input_ids`` has fewer than 2 rows.
        """
        if input_ids.size(0) < 2:
            raise ValueError(
                f"train_step requires batch_size >= 2 for in-batch negatives "
                f"to exist, got {input_ids.size(0)}."
            )

        self.model.train()
        input_ids = input_ids.to(self.device)
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device)

        with torch.autocast(
            device_type=self.device, dtype=torch.float16, enabled=self._use_amp,
        ):
            emb_a = self._embed_fn(input_ids, attention_mask)
            emb_b = self._embed_fn(input_ids, attention_mask)
            loss = contrastive_loss(emb_a, emb_b, temperature=self.temperature)

        self.optimizer.zero_grad()
        self._scaler.scale(loss).backward()
        self._scaler.unscale_(self.optimizer)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        self._scaler.step(self.optimizer)
        self._scaler.update()
        return loss.item()

    def train_step_pairs(
        self,
        q_input_ids: torch.Tensor,
        q_attention_mask: Optional[torch.Tensor],
        a_input_ids: torch.Tensor,
        a_attention_mask: Optional[torch.Tensor],
    ) -> float:
        """Run one supervised contrastive step on a batch of (question, answer) pairs.

        Unlike ``train_step``'s SimCSE self-pairs (the same input embedded
        twice), this embeds two genuinely *different* inputs — real
        questions and their real answer passages — so the loss directly
        optimizes the retrieval task itself (does this passage answer this
        query) instead of a same-passage proxy.

        Args:
            q_input_ids: Question token ids, shape ``(batch, q_seq_len)``.
                ``batch`` must be at least 2 (see ``train_step``).
            q_attention_mask: Optional question padding mask.
            a_input_ids: Answer token ids, shape ``(batch, a_seq_len)``,
                row-aligned with ``q_input_ids`` (row ``i``'s answer must
                answer row ``i``'s question).
            a_attention_mask: Optional answer padding mask.

        Returns:
            The scalar loss value for this step (Python float).

        Raises:
            ValueError: If ``q_input_ids`` has fewer than 2 rows.
        """
        if q_input_ids.size(0) < 2:
            raise ValueError(
                f"train_step_pairs requires batch_size >= 2 for in-batch "
                f"negatives to exist, got {q_input_ids.size(0)}."
            )

        self.model.train()
        q_input_ids = q_input_ids.to(self.device)
        a_input_ids = a_input_ids.to(self.device)
        if q_attention_mask is not None:
            q_attention_mask = q_attention_mask.to(self.device)
        if a_attention_mask is not None:
            a_attention_mask = a_attention_mask.to(self.device)

        with torch.autocast(
            device_type=self.device, dtype=torch.float16, enabled=self._use_amp,
        ):
            emb_q = self._embed_fn(q_input_ids, q_attention_mask)
            emb_a = self._embed_fn(a_input_ids, a_attention_mask)
            loss = contrastive_loss(emb_q, emb_a, temperature=self.temperature)

        self.optimizer.zero_grad()
        self._scaler.scale(loss).backward()
        self._scaler.unscale_(self.optimizer)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        self._scaler.step(self.optimizer)
        self._scaler.update()
        return loss.item()

    def _run_loop(
        self,
        loader: Iterable,
        total_steps: int,
        log_every: int,
        on_log: Optional[Callable[[int, float], None]],
        step_fn: Callable[..., float],
        log_prefix: str,
        start_step: int = 0,
        checkpoint_every: int = 0,
        on_checkpoint: Optional[Callable[[int], None]] = None,
    ) -> None:
        """Shared cycling/logging/checkpointing loop for ``train``/``train_pairs``.

        Cycles ``loader`` indefinitely so training can run for more steps
        than there are batches in the dataset, mirroring ``Trainer.train()``.
        Each batch yielded by ``loader`` is unpacked and passed positionally
        to ``step_fn``.

        Args:
            start_step: Resume point — the loop runs steps
                ``start_step + 1 .. total_steps`` instead of ``1 .. total_steps``,
                so a long run interrupted partway through can continue from
                where it left off rather than restarting at step 0. The caller
                is responsible for having already restored the model/optimizer
                state that step count corresponds to.
            checkpoint_every: Invoke ``on_checkpoint(step)`` every this many
                steps, in addition to (and independently of) logging. ``0``
                disables checkpointing — the default, since this loop has no
                opinion on *how* a checkpoint should be written (that's the
                caller's job, e.g. via ``save_lora``'s ``extra=`` parameter).
            on_checkpoint: Callback invoked with the current step number at
                each ``checkpoint_every`` boundary.
        """
        step = start_step
        running_loss = 0.0
        data_iter = iter(loader)
        while step < total_steps:
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                batch = next(data_iter)

            running_loss += step_fn(*batch)
            step += 1

            if log_every and step % log_every == 0:
                avg_loss = running_loss / log_every
                print(f"  {log_prefix} step {step:>6} / {total_steps} | loss {avg_loss:.4f}")
                if on_log is not None:
                    on_log(step, avg_loss)
                running_loss = 0.0

            if checkpoint_every and on_checkpoint is not None and step % checkpoint_every == 0:
                on_checkpoint(step)

    def train(
        self,
        loader: Iterable[tuple[torch.Tensor, torch.Tensor]],
        total_steps: int,
        log_every: int = 50,
        on_log: Optional[Callable[[int, float], None]] = None,
        start_step: int = 0,
        checkpoint_every: int = 0,
        on_checkpoint: Optional[Callable[[int], None]] = None,
    ) -> None:
        """Run ``train_step`` repeatedly until ``total_steps`` is reached.

        Args:
            loader: Iterable of ``(input_ids, attention_mask)`` batches, e.g.
                a ``DataLoader`` over ``PassageDataset`` with
                ``collate_fn=collate_passages``. Every batch must have at
                least 2 rows (see ``train_step``).
            total_steps: Number of ``train_step`` calls to run, counted from
                ``start_step`` (the absolute target, not an additional count —
                resuming at ``start_step=400`` with ``total_steps=1000`` runs
                600 more steps, mirroring ``Trainer``'s convention).
            log_every: Print (and invoke ``on_log`` with) the mean loss over
                the last ``log_every`` steps, every ``log_every`` steps.
            on_log: Optional callback invoked as ``(step, avg_loss)`` at each
                ``log_every`` boundary, in addition to the printed line.
            start_step: Resume point; see ``_run_loop``.
            checkpoint_every: See ``_run_loop``. ``0`` (default) disables
                checkpointing.
            on_checkpoint: See ``_run_loop``.
        """
        self._run_loop(
            loader, total_steps, log_every, on_log, self.train_step, "embed-tune",
            start_step=start_step, checkpoint_every=checkpoint_every, on_checkpoint=on_checkpoint,
        )

    def train_pairs(
        self,
        loader: Iterable[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
        total_steps: int,
        log_every: int = 50,
        on_log: Optional[Callable[[int, float], None]] = None,
        start_step: int = 0,
        checkpoint_every: int = 0,
        on_checkpoint: Optional[Callable[[int], None]] = None,
    ) -> None:
        """Run ``train_step_pairs`` repeatedly until ``total_steps`` is reached.

        Args:
            loader: Iterable of ``(q_input_ids, q_attention_mask, a_input_ids,
                a_attention_mask)`` batches, e.g. a ``DataLoader`` over
                ``QAPairDataset`` with ``collate_fn=collate_qa_pairs``. Every
                batch must have at least 2 rows (see ``train_step_pairs``).
            total_steps: Number of ``train_step_pairs`` calls to run, counted
                from ``start_step`` (see ``train``).
            log_every: Print (and invoke ``on_log`` with) the mean loss over
                the last ``log_every`` steps, every ``log_every`` steps.
            on_log: Optional callback invoked as ``(step, avg_loss)`` at each
                ``log_every`` boundary, in addition to the printed line.
            start_step: Resume point; see ``_run_loop``.
            checkpoint_every: See ``_run_loop``. ``0`` (default) disables
                checkpointing.
            on_checkpoint: See ``_run_loop``.
        """
        self._run_loop(
            loader, total_steps, log_every, on_log, self.train_step_pairs, "embed-tune (qa)",
            start_step=start_step, checkpoint_every=checkpoint_every, on_checkpoint=on_checkpoint,
        )
