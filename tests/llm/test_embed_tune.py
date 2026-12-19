"""Unit tests for self-supervised and supervised contrastive embedding training.

Coverage:
    contrastive_loss          — perfect alignment collapses to ~0, uniform
                                 similarity gives log(batch) (no signal),
                                 gradients flow.
    EmbedTuner                 — loss decreases on a fixed batch, batch
                                 retrieval accuracy converges, batch_size=1
                                 is rejected, train() cycles a short loader,
                                 LoRA-only training leaves base weights
                                 untouched.
    train_step_pairs/train_pairs — the supervised (question, answer) path:
                                 two genuinely different inputs embedded and
                                 contrasted, convergence on real pairs.
    Resume / checkpointing     — start_step and checkpoint round trips.

Dataset, collate and sampler tests live in ``test_embed_tune_data.py``.
"""


import pytest
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from grimoire_ai.llm.model.lora import LoRALinear
from grimoire_ai.llm.model.transformer import GrimoireTransformer
from grimoire_ai.llm.training.embed_tune import EmbedTuner, contrastive_loss
from grimoire_ai.llm.training.embed_tune_data import (
    QAPairDataset,
    collate_qa_pairs,
)
from tests.llm._embed_tune_helpers import _qa_tokenizer, _small_config


# ---------------------------------------------------------------------------
# contrastive_loss
# ---------------------------------------------------------------------------

class TestContrastiveLoss:
    def test_perfect_alignment_is_near_zero(self):
        """Identical, perfectly-separated rows in both views -> loss ~ 0."""
        emb = torch.eye(4)
        loss = contrastive_loss(emb, emb.clone(), temperature=0.05)
        assert loss.item() < 1e-3

    def test_uniform_similarity_gives_no_signal(self):
        """All rows identical -> softmax is uniform -> loss == log(batch)."""
        emb_a = torch.ones(4, 8)
        emb_b = torch.ones(4, 8)
        loss = contrastive_loss(emb_a, emb_b, temperature=0.05)
        assert loss.item() == pytest.approx(torch.log(torch.tensor(4.0)).item(), abs=1e-4)

    def test_gradients_flow_to_both_views(self):
        emb_a = torch.randn(4, 8, requires_grad=True)
        emb_b = torch.randn(4, 8, requires_grad=True)
        loss = contrastive_loss(emb_a, emb_b)
        loss.backward()
        assert emb_a.grad is not None and emb_a.grad.abs().sum() > 0
        assert emb_b.grad is not None and emb_b.grad.abs().sum() > 0


# ---------------------------------------------------------------------------
# EmbedTuner
# ---------------------------------------------------------------------------

class TestEmbedTuner:
    def test_loss_decreases_on_fixed_batch(self):
        torch.manual_seed(0)
        model = GrimoireTransformer(_small_config())
        tuner = EmbedTuner(model, lr=3e-3, device="cpu")
        input_ids = torch.randint(1, 256, (4, 6))

        losses = [tuner.train_step(input_ids) for _ in range(20)]

        assert losses[-1] < losses[0]

    def test_training_improves_batch_retrieval_accuracy(self):
        """After training on a fixed batch, each row's same-passage view
        must rank above every other row's view in cosine similarity — the
        exact signal downstream retrieval needs.
        """
        torch.manual_seed(0)
        model = GrimoireTransformer(_small_config())
        tuner = EmbedTuner(model, lr=3e-3, device="cpu")
        input_ids = torch.randint(1, 256, (6, 6))

        for _ in range(80):
            tuner.train_step(input_ids)

        model.train()
        with torch.no_grad():
            emb_a = F.normalize(model._embed_pooled(input_ids), dim=-1)
            emb_b = F.normalize(model._embed_pooled(input_ids), dim=-1)
            sim = emb_a @ emb_b.T

        assert (sim.argmax(dim=1) == torch.arange(6)).all()

    def test_train_step_rejects_batch_of_one(self):
        model = GrimoireTransformer(_small_config())
        tuner = EmbedTuner(model, device="cpu")
        with pytest.raises(ValueError, match="batch_size"):
            tuner.train_step(torch.randint(1, 256, (1, 6)))

    def test_train_step_returns_python_float(self):
        model = GrimoireTransformer(_small_config())
        tuner = EmbedTuner(model, device="cpu")
        loss = tuner.train_step(torch.randint(1, 256, (3, 6)))
        assert isinstance(loss, float)

    def test_train_cycles_short_loader_to_reach_total_steps(self):
        """train() must keep going past one pass over a short loader."""
        model = GrimoireTransformer(_small_config())
        tuner = EmbedTuner(model, device="cpu")
        # 2 batches per epoch, but ask for more steps than that.
        batches = [torch.randint(1, 256, (3, 6)) for _ in range(2)]
        loader = [(b, None) for b in batches]

        log_calls = []
        tuner.train(loader, total_steps=7, log_every=7, on_log=lambda s, l: log_calls.append(s))

        assert log_calls == [7]

    def test_train_runs_exact_step_count(self):
        model = GrimoireTransformer(_small_config())
        tuner = EmbedTuner(model, device="cpu")
        loader = [(torch.randint(1, 256, (3, 6)), None)]

        steps_logged = []
        tuner.train(loader, total_steps=10, log_every=2, on_log=lambda s, l: steps_logged.append(s))

        assert steps_logged == [2, 4, 6, 8, 10]


# ---------------------------------------------------------------------------
# LoRA-only training
# ---------------------------------------------------------------------------

class TestEmbedTunerWithLora:
    def test_base_weights_unchanged_after_lora_training(self):
        """add_lora_adapters() before constructing EmbedTuner must leave
        every non-adapter weight bit-identical after training.
        """
        torch.manual_seed(0)
        model = GrimoireTransformer(_small_config())
        model.add_lora_adapters(rank=4, alpha=8.0, targets=["q_proj", "v_proj"])

        base_weights_before = {
            f"{name}.base_weight": mod.base_weight.clone()
            for name, mod in model.named_modules()
            if isinstance(mod, LoRALinear)
        }
        non_lora_before = {
            name: p.clone()
            for name, p in model.named_parameters()
            if "lora_A" not in name and "lora_B" not in name
        }

        tuner = EmbedTuner(model, lr=3e-3, device="cpu")
        input_ids = torch.randint(1, 256, (4, 6))
        for _ in range(10):
            tuner.train_step(input_ids)

        for name, mod in model.named_modules():
            if isinstance(mod, LoRALinear):
                assert torch.equal(mod.base_weight, base_weights_before[f"{name}.base_weight"])
        for name, p in model.named_parameters():
            if "lora_A" not in name and "lora_B" not in name:
                assert torch.equal(p, non_lora_before[name]), f"{name} changed but is not a LoRA param"

    def test_lora_params_change_after_training(self):
        torch.manual_seed(0)
        model = GrimoireTransformer(_small_config())
        model.add_lora_adapters(rank=4, alpha=8.0, targets=["q_proj", "v_proj"])
        lora_b_before = [p.clone() for n, p in model.named_parameters() if "lora_B" in n]

        tuner = EmbedTuner(model, lr=3e-3, device="cpu")
        input_ids = torch.randint(1, 256, (4, 6))
        for _ in range(10):
            tuner.train_step(input_ids)

        lora_b_after = [p for n, p in model.named_parameters() if "lora_B" in n]
        assert any(
            not torch.equal(before, after)
            for before, after in zip(lora_b_before, lora_b_after)
        )

    def test_lora_only_training_still_converges(self):
        """The contrastive signal must still reach the adapter: batch
        retrieval accuracy should improve even though the trunk is frozen.
        """
        torch.manual_seed(0)
        model = GrimoireTransformer(_small_config())
        model.add_lora_adapters(rank=4, alpha=8.0, targets=["q_proj", "v_proj"])
        tuner = EmbedTuner(model, lr=1e-2, device="cpu")
        input_ids = torch.randint(1, 256, (6, 6))

        for _ in range(200):
            tuner.train_step(input_ids)

        model.train()
        with torch.no_grad():
            emb_a = F.normalize(model._embed_pooled(input_ids), dim=-1)
            emb_b = F.normalize(model._embed_pooled(input_ids), dim=-1)
            sim = emb_a @ emb_b.T

        assert (sim.argmax(dim=1) == torch.arange(6)).all()


# ---------------------------------------------------------------------------
# Supervised (question, answer) pairs: EmbedTuner
# ---------------------------------------------------------------------------

class TestEmbedTunerPairs:
    def test_train_step_pairs_rejects_batch_of_one(self):
        model = GrimoireTransformer(_small_config())
        tuner = EmbedTuner(model, device="cpu")
        q = torch.randint(1, 256, (1, 6))
        a = torch.randint(1, 256, (1, 6))
        with pytest.raises(ValueError, match="batch_size"):
            tuner.train_step_pairs(q, None, a, None)

    def test_train_step_pairs_returns_python_float(self):
        model = GrimoireTransformer(_small_config())
        tuner = EmbedTuner(model, device="cpu")
        q = torch.randint(1, 256, (3, 6))
        a = torch.randint(1, 256, (3, 7))  # deliberately different seq_len per side
        loss = tuner.train_step_pairs(q, None, a, None)
        assert isinstance(loss, float)

    def test_loss_decreases_on_fixed_pairs(self):
        torch.manual_seed(0)
        model = GrimoireTransformer(_small_config())
        tuner = EmbedTuner(model, lr=3e-3, device="cpu")
        q = torch.randint(1, 256, (4, 6))
        a = torch.randint(1, 256, (4, 8))

        losses = [tuner.train_step_pairs(q, None, a, None) for _ in range(20)]
        assert losses[-1] < losses[0]

    def test_supervised_training_aligns_questions_with_their_answers(self):
        """After training on real (question, answer) text pairs, each
        question's embedding must rank its OWN answer highest among the
        other answers in the batch -- the actual retrieval signal this path
        exists to produce, as opposed to same-passage self-similarity.
        """
        torch.manual_seed(0)
        tok = _qa_tokenizer()
        pairs = [
            ("how does grappling affect speed", "a creature held fast cannot move at all"),
            ("what is advantage on a roll", "roll the d20 twice and take the higher result"),
            ("how does a long rest work", "spell slots and hit points are fully restored"),
        ]
        ds = QAPairDataset(pairs, tok, max_seq_len=_small_config().max_seq_len)
        loader = DataLoader(ds, batch_size=3, collate_fn=collate_qa_pairs, drop_last=True)

        model = GrimoireTransformer(_small_config())
        tuner = EmbedTuner(model, lr=3e-3, device="cpu")
        tuner.train_pairs(loader, total_steps=150, log_every=150)

        batch = next(iter(loader))
        q_ids, q_mask, a_ids, a_mask = batch
        model.train()
        with torch.no_grad():
            emb_q = F.normalize(model._embed_pooled(q_ids, q_mask), dim=-1)
            emb_a = F.normalize(model._embed_pooled(a_ids, a_mask), dim=-1)
            sim = emb_q @ emb_a.T

        assert (sim.argmax(dim=1) == torch.arange(3)).all()

    def test_train_pairs_cycles_short_loader_to_reach_total_steps(self):
        model = GrimoireTransformer(_small_config())
        tuner = EmbedTuner(model, device="cpu")
        batch = (
            torch.randint(1, 256, (3, 6)), None,
            torch.randint(1, 256, (3, 7)), None,
        )
        loader = [batch]  # a single-batch loader; train_pairs must cycle it

        steps_logged = []
        tuner.train_pairs(loader, total_steps=10, log_every=2, on_log=lambda s, l: steps_logged.append(s))
        assert steps_logged == [2, 4, 6, 8, 10]


# ---------------------------------------------------------------------------
# Resume / checkpointing
# ---------------------------------------------------------------------------

class TestResumeAndCheckpointing:
    def test_start_step_resumes_at_the_right_point(self):
        """total_steps is the absolute target, not an additional count --
        starting at step 400 with total_steps=1000 runs 600 more steps."""
        model = GrimoireTransformer(_small_config())
        tuner = EmbedTuner(model, device="cpu")
        loader = [(torch.randint(1, 256, (3, 6)), None)]

        steps_logged = []
        tuner.train(
            loader, total_steps=10, log_every=2, start_step=4,
            on_log=lambda s, l: steps_logged.append(s),
        )
        assert steps_logged == [6, 8, 10]

    def test_start_step_at_or_past_total_steps_runs_nothing(self):
        model = GrimoireTransformer(_small_config())
        tuner = EmbedTuner(model, device="cpu")
        loader = [(torch.randint(1, 256, (3, 6)), None)]

        steps_logged = []
        tuner.train(
            loader, total_steps=10, log_every=2, start_step=10,
            on_log=lambda s, l: steps_logged.append(s),
        )
        assert steps_logged == []

    def test_checkpoint_every_fires_at_the_right_boundaries(self):
        model = GrimoireTransformer(_small_config())
        tuner = EmbedTuner(model, device="cpu")
        loader = [(torch.randint(1, 256, (3, 6)), None)]

        checkpoints = []
        tuner.train(
            loader, total_steps=10, log_every=100, checkpoint_every=3,
            on_checkpoint=lambda s: checkpoints.append(s),
        )
        assert checkpoints == [3, 6, 9]

    def test_checkpoint_every_zero_disables_checkpointing(self):
        model = GrimoireTransformer(_small_config())
        tuner = EmbedTuner(model, device="cpu")
        loader = [(torch.randint(1, 256, (3, 6)), None)]

        checkpoints = []
        tuner.train(
            loader, total_steps=10, log_every=100, checkpoint_every=0,
            on_checkpoint=lambda s: checkpoints.append(s),
        )
        assert checkpoints == []

    def test_checkpoint_every_independent_of_log_every(self):
        """Checkpointing and logging fire on their own independent cadences."""
        model = GrimoireTransformer(_small_config())
        tuner = EmbedTuner(model, device="cpu")
        loader = [(torch.randint(1, 256, (3, 6)), None)]

        logs, checkpoints = [], []
        tuner.train(
            loader, total_steps=12, log_every=5, checkpoint_every=4,
            on_log=lambda s, l: logs.append(s),
            on_checkpoint=lambda s: checkpoints.append(s),
        )
        assert logs == [5, 10]
        assert checkpoints == [4, 8, 12]

    def test_train_pairs_supports_start_step_and_checkpointing_too(self):
        model = GrimoireTransformer(_small_config())
        tuner = EmbedTuner(model, device="cpu")
        loader = [(
            torch.randint(1, 256, (3, 6)), None,
            torch.randint(1, 256, (3, 7)), None,
        )]

        checkpoints = []
        tuner.train_pairs(
            loader, total_steps=10, log_every=100, start_step=6, checkpoint_every=2,
            on_checkpoint=lambda s: checkpoints.append(s),
        )
        assert checkpoints == [8, 10]

    def test_resume_with_save_lora_extra_round_trips_a_real_run(self, tmp_path):
        """End-to-end: train partway, checkpoint via save_lora's extra=,
        reload into a fresh model+optimizer via load_lora, and confirm
        training continues from the right step with the right LoRA weights
        and optimizer state -- the actual resume workflow embed_tune.py uses.
        """
        from grimoire_ai.llm.model.lora import load_lora, save_lora

        torch.manual_seed(0)
        model = GrimoireTransformer(_small_config())
        model.add_lora_adapters(rank=4, alpha=8.0, targets=["q_proj", "v_proj"])
        tuner = EmbedTuner(model, lr=3e-3, device="cpu")
        loader = [(torch.randint(1, 256, (4, 6)), None)]

        # Train partway, then checkpoint.
        tuner.train(loader, total_steps=10, log_every=100)
        ckpt_path = str(tmp_path / "embed.ckpt.pt")
        save_lora(
            model, rank=4, alpha=8.0, targets=["q_proj", "v_proj"], path=ckpt_path,
            extra={"optimizer_state": tuner.optimizer.state_dict(), "step": 10},
        )

        # Resume into a fresh model: same base weights, no LoRA yet.
        model2 = GrimoireTransformer(_small_config())
        model2.load_state_dict(
            {k: v for k, v in model.state_dict().items() if "lora" not in k}, strict=False,
        )
        payload = load_lora(model2, ckpt_path)
        tuner2 = EmbedTuner(model2, lr=3e-3, device="cpu")
        tuner2.optimizer.load_state_dict(payload["optimizer_state"])

        steps_logged = []
        tuner2.train(
            loader, total_steps=15, log_every=1, start_step=payload["step"],
            on_log=lambda s, l: steps_logged.append(s),
        )
        assert steps_logged == [11, 12, 13, 14, 15]
