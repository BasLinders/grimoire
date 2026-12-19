"""Datasets, collate functions and batch sampler for ``embed_tune``.

The data side of contrastive embedding training, split out of
``embed_tune.py`` (which keeps ``contrastive_loss`` and ``EmbedTuner``):

* ``PassageDataset`` / ``collate_passages`` -- self-supervised SimCSE path.
* ``QAPairDataset`` / ``collate_qa_pairs`` -- supervised (question, answer) path.
* ``DocumentGroupedBatchSampler`` -- hard-negative batching.

See the ``embed_tune`` module docstring for why each exists.  All public
names are re-exported from ``grimoire_ai.llm.training.embed_tune``.
"""

import random
from typing import Iterable, Optional

import torch
from torch.utils.data import Dataset

from grimoire_ai.llm.tokenizer.bpe import BytePairEncoder
from grimoire_ai.llm.tokenizer.special_tokens import BOS_ID, PAD_ID



def _right_pad_batch(seqs: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """Right-pad a batch of variable-length 1-D token-id tensors with ``PAD_ID``.

    Shared by ``collate_passages`` and ``collate_qa_pairs``. Right-padding
    (not the left-padding ``PaddingCollator`` uses for causal LM training) is
    fine here: ``_embed_pooled`` masks padded positions out of the mean pool
    rather than feeding them through autoregressive attention, so there is no
    "padding mid-context" hazard to avoid.

    Args:
        seqs: A list of variable-length 1-D token-id tensors.

    Returns:
        ``(input_ids, attention_mask)``, both of shape
        ``(len(seqs), max_len)``, where ``max_len`` is the longest sequence.
    """
    width = max(seq.size(0) for seq in seqs)
    input_ids = torch.full((len(seqs), width), PAD_ID, dtype=torch.long)
    attention_mask = torch.zeros((len(seqs), width), dtype=torch.long)
    for row, seq in enumerate(seqs):
        input_ids[row, : seq.size(0)] = seq
        attention_mask[row, : seq.size(0)] = 1
    return input_ids, attention_mask


class PassageDataset(Dataset):
    """Corpus passages, tokenized on access for contrastive training batches.

    Tokenization mirrors ``InferenceEngine.embed`` exactly (``BOS`` prefix,
    truncate to ``max_seq_len``) so a LoRA adapter trained here sees the same
    token layout it will see at inference time through that method.

    Tokenization happens lazily in ``__getitem__``, not up front: a
    real-sized corpus chunks into millions of passages (e.g. ~2M for the
    455 MB Saga corpus), and a fixed number of training steps only ever
    touches a small, randomly-sampled fraction of them. Eagerly tokenizing
    every passage before training starts would mean paying that cost for
    passages the run never uses.
    """

    def __init__(
        self,
        passages: list[str],
        tokenizer: BytePairEncoder,
        max_seq_len: int,
    ) -> None:
        """Store the passages and tokenizer for on-access encoding.

        Args:
            passages: Passage strings (e.g. from ``chunk_text``). Order is
                preserved; no domain knowledge about their content is used.
            tokenizer: A loaded ``BytePairEncoder``.
            max_seq_len: Sequences longer than this (including the ``BOS``
                token) are truncated.
        """
        self._passages = passages
        self._tokenizer = tokenizer
        self._max_seq_len = max_seq_len

    def __len__(self) -> int:
        return len(self._passages)

    def __getitem__(self, idx: int) -> torch.Tensor:
        ids = [BOS_ID] + self._tokenizer.encode(self._passages[idx])[: self._max_seq_len - 1]
        return torch.tensor(ids, dtype=torch.long)


def collate_passages(batch: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """Right-pad a batch of token-id sequences with ``PAD_ID``.

    Args:
        batch: A list of variable-length 1-D token-id tensors, as returned
            by ``PassageDataset.__getitem__``.

    Returns:
        ``(input_ids, attention_mask)``, both of shape
        ``(batch_size, max_len)``, where ``max_len`` is the longest sequence
        in this batch.
    """
    return _right_pad_batch(batch)


class QAPairDataset(Dataset):
    """Tokenized (question, answer) pairs for supervised contrastive training.

    Tokenization mirrors ``PassageDataset`` (``BOS`` prefix, truncate to
    ``max_seq_len``, lazily in ``__getitem__``) so the question and answer
    sides see the same token layout as everything else this module produces.
    """

    def __init__(
        self,
        pairs: list[tuple[str, str]],
        tokenizer: BytePairEncoder,
        max_seq_len: int,
    ) -> None:
        """Store the pairs and tokenizer for on-access encoding.

        Args:
            pairs: ``(question, answer)`` text pairs, e.g. from
                ``grimoire_ai.llm.data.qa_pairs.load_qa_pairs``.
            tokenizer: A loaded ``BytePairEncoder``.
            max_seq_len: Sequences longer than this (including the ``BOS``
                token) are truncated, applied independently to each side.
        """
        self._pairs = pairs
        self._tokenizer = tokenizer
        self._max_seq_len = max_seq_len

    def __len__(self) -> int:
        return len(self._pairs)

    def _encode(self, text: str) -> torch.Tensor:
        ids = [BOS_ID] + self._tokenizer.encode(text)[: self._max_seq_len - 1]
        return torch.tensor(ids, dtype=torch.long)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        question, answer = self._pairs[idx]
        return self._encode(question), self._encode(answer)


def collate_qa_pairs(
    batch: list[tuple[torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Right-pad a batch of ``(question, answer)`` token-id pairs.

    Questions and answers are padded *independently* — a long answer must
    not force every question in the batch to pad to that length, and vice
    versa.

    Args:
        batch: A list of ``(question_ids, answer_ids)`` tuples, as returned
            by ``QAPairDataset.__getitem__``.

    Returns:
        ``(q_input_ids, q_attention_mask, a_input_ids, a_attention_mask)``.
        The two sides may have different padded widths.
    """
    questions, answers = zip(*batch)
    q_input_ids, q_attention_mask = _right_pad_batch(list(questions))
    a_input_ids, a_attention_mask = _right_pad_batch(list(answers))
    return q_input_ids, q_attention_mask, a_input_ids, a_attention_mask


class DocumentGroupedBatchSampler:
    """Yields batches with several passages per source document.

    Each batch is built from ``docs_per_batch = batch_size // passages_per_doc``
    documents, sampling ``passages_per_doc`` passages from each (with
    replacement, since a fixed number of training steps only ever touches a
    small fraction of a real corpus anyway — see ``PassageDataset``). The
    result: every batch's negatives are a mix of same-document near-misses
    (hard — close in topic and vocabulary, but a different fact) and
    cross-document negatives (easy — unrelated content), rather than being
    uniformly easy the way pure random batching is.

    Meant to be passed as a ``DataLoader``'s ``batch_sampler``, e.g.
    ``DataLoader(dataset, batch_sampler=sampler, collate_fn=collate_passages)``.
    """

    def __init__(
        self,
        doc_ids: list[int],
        batch_size: int,
        passages_per_doc: int = 4,
        num_batches: int = 1000,
        seed: Optional[int] = None,
    ) -> None:
        """Group passage indices by document and set up batch sampling.

        Args:
            doc_ids: One document id per passage, aligned with the dataset
                this sampler will be used against (e.g. the index of the
                source file each passage was chunked from).
            batch_size: Passages per batch. Must be a multiple of
                ``passages_per_doc``.
            passages_per_doc: Passages sampled from each chosen document per
                batch. Must be at least 2 -- with 1, a document contributes
                no same-document negative at all.
            num_batches: Length of one pass over this sampler (it samples
                with replacement, so this is just where ``EmbedTuner.train``'s
                cycling logic restarts iteration, not a hard corpus limit).
            seed: Optional seed for reproducible batch composition.

        Raises:
            ValueError: If ``batch_size`` isn't a multiple of
                ``passages_per_doc``, if ``passages_per_doc < 2``, or if no
                document has at least ``passages_per_doc`` passages.
        """
        if passages_per_doc < 2:
            raise ValueError(
                f"passages_per_doc must be >= 2 for same-document negatives "
                f"to exist, got {passages_per_doc}."
            )
        if batch_size % passages_per_doc != 0:
            raise ValueError(
                f"batch_size ({batch_size}) must be a multiple of "
                f"passages_per_doc ({passages_per_doc})."
            )

        by_doc: dict[int, list[int]] = {}
        for idx, doc_id in enumerate(doc_ids):
            by_doc.setdefault(doc_id, []).append(idx)
        self._docs = [idxs for idxs in by_doc.values() if len(idxs) >= passages_per_doc]
        if not self._docs:
            raise ValueError(
                f"No document has >= passages_per_doc ({passages_per_doc}) passages; "
                f"cannot form same-document batches."
            )

        self._passages_per_doc = passages_per_doc
        self._docs_per_batch = batch_size // passages_per_doc
        self._num_batches = num_batches
        self._rng = random.Random(seed)

    def __iter__(self) -> Iterable[list[int]]:
        for _ in range(self._num_batches):
            chosen_docs = self._rng.sample(
                self._docs, k=min(self._docs_per_batch, len(self._docs))
            )
            batch: list[int] = []
            for doc_idxs in chosen_docs:
                batch.extend(self._rng.sample(doc_idxs, k=self._passages_per_doc))
            yield batch

    def __len__(self) -> int:
        return self._num_batches
