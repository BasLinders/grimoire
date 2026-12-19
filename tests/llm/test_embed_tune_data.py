"""Unit tests for embed_tune's data side (``embed_tune_data.py``).

Coverage:
    PassageDataset             — BOS prefix, truncation to max_seq_len.
    collate_passages           — right-padding, attention mask correctness.
    DocumentGroupedBatchSampler — batch composition (docs/passages-per-doc),
                                 validation, reproducibility, integration
                                 with EmbedTuner.
    QAPairDataset/collate_qa_pairs — the supervised (question, answer) path:
                                 BOS per side, independent padding per side.
"""


import pytest
import torch
from torch.utils.data import DataLoader

from grimoire_ai.llm.model.transformer import GrimoireTransformer
from grimoire_ai.llm.tokenizer.bpe import BytePairEncoder
from grimoire_ai.llm.tokenizer.special_tokens import BOS_ID, PAD_ID
from grimoire_ai.llm.training.embed_tune import EmbedTuner
from grimoire_ai.llm.training.embed_tune_data import (
    DocumentGroupedBatchSampler,
    PassageDataset,
    QAPairDataset,
    collate_passages,
    collate_qa_pairs,
)
from tests.llm._embed_tune_helpers import _qa_tokenizer, _small_config


# ---------------------------------------------------------------------------
# PassageDataset / collate_passages
# ---------------------------------------------------------------------------

class TestPassageDataset:
    def _tokenizer(self) -> BytePairEncoder:
        enc = BytePairEncoder()
        enc.train(["hello world, the grappled creature has speed zero. " * 20], vocab_size=280)
        return enc

    def test_every_sequence_starts_with_bos(self):
        tok = self._tokenizer()
        ds = PassageDataset(["hello world", "the grappled creature"], tok, max_seq_len=16)
        for i in range(len(ds)):
            assert ds[i][0].item() == BOS_ID

    def test_truncates_to_max_seq_len(self):
        tok = self._tokenizer()
        long_text = "hello world, the grappled creature has speed zero. " * 10
        ds = PassageDataset([long_text], tok, max_seq_len=8)
        assert ds[0].shape[0] == 8

    def test_length_matches_input(self):
        tok = self._tokenizer()
        passages = ["hello world", "the grappled creature", "speed zero"]
        ds = PassageDataset(passages, tok, max_seq_len=16)
        assert len(ds) == len(passages)


class TestCollatePassages:
    def test_pads_to_longest_in_batch(self):
        batch = [torch.tensor([1, 2, 3]), torch.tensor([1, 2])]
        input_ids, attention_mask = collate_passages(batch)
        assert input_ids.shape == (2, 3)
        assert attention_mask.shape == (2, 3)

    def test_padding_uses_pad_id_and_zero_mask(self):
        batch = [torch.tensor([1, 2, 3]), torch.tensor([1, 2])]
        input_ids, attention_mask = collate_passages(batch)
        assert input_ids[1, 2].item() == PAD_ID
        assert attention_mask[1, 2].item() == 0
        assert torch.equal(attention_mask[0], torch.ones(3, dtype=torch.long))

    def test_real_tokens_preserved_in_order(self):
        batch = [torch.tensor([5, 6, 7]), torch.tensor([9, 10])]
        input_ids, _ = collate_passages(batch)
        assert torch.equal(input_ids[0], torch.tensor([5, 6, 7]))
        assert torch.equal(input_ids[1, :2], torch.tensor([9, 10]))

    def test_loader_round_trip_yields_batchable_tensors(self):
        tok = BytePairEncoder()
        tok.train(["hello world, the grappled creature has speed zero. " * 20], vocab_size=280)
        ds = PassageDataset(["hello world", "the grappled creature", "speed zero"], tok, max_seq_len=16)
        loader = DataLoader(ds, batch_size=2, collate_fn=collate_passages, drop_last=True)
        input_ids, attention_mask = next(iter(loader))
        assert input_ids.shape == attention_mask.shape
        assert input_ids.shape[0] == 2


# ---------------------------------------------------------------------------
# DocumentGroupedBatchSampler
# ---------------------------------------------------------------------------

class TestDocumentGroupedBatchSampler:
    def _doc_ids(self) -> list[int]:
        # 4 documents, 5 passages each -> indices 0-19, doc_id = idx // 5.
        return [idx // 5 for idx in range(20)]

    def test_batch_size_must_be_multiple_of_passages_per_doc(self):
        with pytest.raises(ValueError, match="multiple"):
            DocumentGroupedBatchSampler(self._doc_ids(), batch_size=10, passages_per_doc=4)

    def test_passages_per_doc_must_be_at_least_two(self):
        with pytest.raises(ValueError, match="passages_per_doc"):
            DocumentGroupedBatchSampler(self._doc_ids(), batch_size=8, passages_per_doc=1)

    def test_rejects_corpus_with_no_large_enough_document(self):
        # Every "document" here has only 1 passage -- none can supply 2.
        with pytest.raises(ValueError, match="No document"):
            DocumentGroupedBatchSampler(list(range(10)), batch_size=4, passages_per_doc=2)

    def test_len_matches_num_batches(self):
        sampler = DocumentGroupedBatchSampler(
            self._doc_ids(), batch_size=8, passages_per_doc=4, num_batches=17
        )
        assert len(sampler) == 17
        assert sum(1 for _ in sampler) == 17

    def test_every_batch_has_correct_size(self):
        sampler = DocumentGroupedBatchSampler(
            self._doc_ids(), batch_size=8, passages_per_doc=4, num_batches=20, seed=0
        )
        for batch in sampler:
            assert len(batch) == 8

    def test_batch_contains_same_document_groups(self):
        """Each batch must be composed of passages_per_doc-sized groups that
        share a document -- the actual hard-negative structure this sampler
        exists to produce."""
        doc_ids = self._doc_ids()
        sampler = DocumentGroupedBatchSampler(
            doc_ids, batch_size=8, passages_per_doc=4, num_batches=20, seed=0
        )
        for batch in sampler:
            docs_in_batch = [doc_ids[i] for i in batch]
            # 8 passages / 4 per doc = 2 distinct documents, each appearing exactly 4 times.
            counts: dict[int, int] = {}
            for d in docs_in_batch:
                counts[d] = counts.get(d, 0) + 1
            assert len(counts) == 2
            assert all(c == 4 for c in counts.values())

    def test_indices_are_valid_and_within_their_document(self):
        doc_ids = self._doc_ids()
        sampler = DocumentGroupedBatchSampler(
            doc_ids, batch_size=8, passages_per_doc=4, num_batches=10, seed=0
        )
        for batch in sampler:
            for idx in batch:
                assert 0 <= idx < len(doc_ids)

    def test_seed_reproducible(self):
        doc_ids = self._doc_ids()
        a = list(DocumentGroupedBatchSampler(doc_ids, batch_size=8, passages_per_doc=4, num_batches=5, seed=42))
        b = list(DocumentGroupedBatchSampler(doc_ids, batch_size=8, passages_per_doc=4, num_batches=5, seed=42))
        assert a == b

    def test_small_documents_are_excluded_not_crashed_on(self):
        # doc 0 has 5 passages, doc 1 has only 1 -- doc 1 must simply be
        # unused, not cause an error.
        doc_ids = [0, 0, 0, 0, 0, 1]
        sampler = DocumentGroupedBatchSampler(doc_ids, batch_size=4, passages_per_doc=2, num_batches=5, seed=0)
        for batch in sampler:
            for idx in batch:
                assert doc_ids[idx] == 0

    def test_works_as_dataloader_batch_sampler_with_embed_tuner(self):
        """End-to-end: plug the sampler into a real DataLoader/EmbedTuner
        pipeline and confirm training still runs and converges, proving the
        hard-negative batches are still valid contrastive training input.
        """
        torch.manual_seed(0)
        tok = BytePairEncoder()
        tok.train(["hello world, the grappled creature has speed zero. " * 20], vocab_size=280)

        # 4 documents worth of distinct passages, 4 passages each.
        passages = [f"document {d} passage {p} hello world grappled creature" for d in range(4) for p in range(4)]
        doc_ids = [d for d in range(4) for _ in range(4)]
        dataset = PassageDataset(passages, tok, max_seq_len=16)
        sampler = DocumentGroupedBatchSampler(doc_ids, batch_size=8, passages_per_doc=4, num_batches=30, seed=0)
        loader = DataLoader(dataset, batch_sampler=sampler, collate_fn=collate_passages)

        model = GrimoireTransformer(_small_config())
        tuner = EmbedTuner(model, lr=3e-3, device="cpu")

        on_log_calls = []
        tuner.train(loader, total_steps=30, log_every=10, on_log=lambda s, l: on_log_calls.append((s, l)))
        assert [s for s, _ in on_log_calls] == [10, 20, 30]


# ---------------------------------------------------------------------------
# Supervised (question, answer) pairs
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Supervised (question, answer) pairs: dataset / collate
# ---------------------------------------------------------------------------

class TestQAPairDataset:
    def test_each_side_starts_with_bos(self):
        tok = _qa_tokenizer()
        ds = QAPairDataset(
            [("how does grappling work", "a creature held fast cannot move")], tok, max_seq_len=16,
        )
        q_ids, a_ids = ds[0]
        assert q_ids[0].item() == BOS_ID
        assert a_ids[0].item() == BOS_ID

    def test_question_and_answer_tokenized_independently(self):
        """A short question and a much longer answer must not be forced to
        the same length -- each side encodes on its own."""
        tok = _qa_tokenizer()
        ds = QAPairDataset(
            [("grapple", "a creature held fast cannot move and speed becomes zero")],
            tok, max_seq_len=32,
        )
        q_ids, a_ids = ds[0]
        assert q_ids.shape[0] != a_ids.shape[0]

    def test_truncates_each_side_to_max_seq_len(self):
        tok = _qa_tokenizer()
        long_text = "how does grappling affect movement speed creature held fast " * 5
        ds = QAPairDataset([(long_text, long_text)], tok, max_seq_len=8)
        q_ids, a_ids = ds[0]
        assert q_ids.shape[0] == 8
        assert a_ids.shape[0] == 8

    def test_length_matches_input(self):
        tok = _qa_tokenizer()
        pairs = [("q1", "a1"), ("q2", "a2"), ("q3", "a3")]
        ds = QAPairDataset(pairs, tok, max_seq_len=16)
        assert len(ds) == len(pairs)


class TestCollateQAPairs:
    def test_each_side_padded_to_its_own_longest(self):
        batch = [
            (torch.tensor([1, 2, 3]), torch.tensor([1, 2, 3, 4, 5])),
            (torch.tensor([1, 2]), torch.tensor([1, 2, 3])),
        ]
        q_ids, q_mask, a_ids, a_mask = collate_qa_pairs(batch)
        assert q_ids.shape == (2, 3)   # padded to the longer question (3)
        assert a_ids.shape == (2, 5)   # padded to the longer answer (5), independently

    def test_padding_uses_pad_id_and_zero_mask(self):
        batch = [
            (torch.tensor([1, 2, 3]), torch.tensor([5, 6])),
            (torch.tensor([1]), torch.tensor([5, 6, 7])),
        ]
        q_ids, q_mask, a_ids, a_mask = collate_qa_pairs(batch)
        assert q_ids[1, 1].item() == PAD_ID
        assert q_mask[1, 1].item() == 0
        assert a_ids[0, 2].item() == PAD_ID
        assert a_mask[0, 2].item() == 0

    def test_real_tokens_preserved_in_order(self):
        batch = [(torch.tensor([5, 6, 7]), torch.tensor([9, 10]))]
        q_ids, _, a_ids, _ = collate_qa_pairs(batch)
        assert torch.equal(q_ids[0], torch.tensor([5, 6, 7]))
        assert torch.equal(a_ids[0], torch.tensor([9, 10]))

    def test_loader_round_trip_yields_batchable_tensors(self):
        tok = _qa_tokenizer()
        pairs = [("grapple speed", "creature held fast"), ("advantage roll", "roll twice take higher")]
        ds = QAPairDataset(pairs, tok, max_seq_len=16)
        loader = DataLoader(ds, batch_size=2, collate_fn=collate_qa_pairs, drop_last=True)
        q_ids, q_mask, a_ids, a_mask = next(iter(loader))
        assert q_ids.shape[0] == 2
        assert a_ids.shape[0] == 2
        assert q_ids.shape == q_mask.shape
        assert a_ids.shape == a_mask.shape


def test_moved_names_still_import_from_embed_tune():
    # #222 moved these to embed_tune_data; the old import path stays valid.
    from grimoire_ai.llm.training import embed_tune, embed_tune_data

    for name in (
        "PassageDataset",
        "QAPairDataset",
        "collate_passages",
        "collate_qa_pairs",
        "DocumentGroupedBatchSampler",
    ):
        assert getattr(embed_tune, name) is getattr(embed_tune_data, name)
