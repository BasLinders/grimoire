"""Shared fixtures for the embed_tune test modules."""

from grimoire_ai.llm.model.config import TransformerConfig
from grimoire_ai.llm.tokenizer.bpe import BytePairEncoder



def _small_config(dropout: float = 0.5) -> TransformerConfig:
    return TransformerConfig(
        vocab_size=256,
        d_model=32,
        n_layers=2,
        n_heads=2,
        n_kv_heads=1,
        d_ff=64,
        max_seq_len=16,
        dropout=dropout,
    )


def _qa_tokenizer() -> BytePairEncoder:
    # BytePairEncoder requires vocab_size >= 262 (6 special + 256 base bytes),
    # but the actual encoded ids for this small fixed vocabulary/text set stay
    # well under _small_config()'s vocab_size (256) in practice -- verified
    # empirically (max id 127) since the model's embedding table has exactly
    # that many rows.
    tok = BytePairEncoder()
    tok.train(
        [
            "how does grappling affect movement speed creature held fast " * 10,
            "what is advantage roll twice take higher result d20 " * 10,
            "how does a long rest recover spell slots hit points " * 10,
        ],
        vocab_size=262,
    )
    return tok
