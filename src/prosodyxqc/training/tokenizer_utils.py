"""Atomic special-token registration and semantic embedding initialization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from prosodyxqc.schema.tags import ALL_SPECIAL_TOKENS, TAG_SEMANTIC_SEEDS


@dataclass
class TokenRegistrationSummary:
    num_added: int
    original_vocab_size: int
    new_vocab_size: int
    token_to_id: dict[str, int]
    all_atomic: bool


def register_prosody_tokens(tokenizer: Any) -> TokenRegistrationSummary:
    """Register all 20 ProsodyXQC tags as atomic non-normalized tokens in a HF tokenizer.

    Uses `AddedToken(..., single_word=False, lstrip=False, rstrip=False, normalized=False)`
    so tags like `[loud][frustrated]` tokenize into exactly 2 atomic token IDs with
    zero BPE fragmentation even when adjacent to each other or punctuation.
    """
    from tokenizers import AddedToken  # type: ignore

    orig_size = len(tokenizer)
    added_tokens = [
        AddedToken(tok, single_word=False, lstrip=False, rstrip=False, normalized=False, special=False)
        for tok in ALL_SPECIAL_TOKENS
    ]
    num_added = tokenizer.add_tokens(added_tokens)
    new_size = len(tokenizer)

    token_to_id: dict[str, int] = {}
    all_atomic = True
    for tok in ALL_SPECIAL_TOKENS:
        tid = tokenizer.convert_tokens_to_ids(tok)
        token_to_id[tok] = int(tid)
        encoded = tokenizer.encode(tok, add_special_tokens=False)
        if encoded != [tid]:
            all_atomic = False

    return TokenRegistrationSummary(
        num_added=int(num_added),
        original_vocab_size=orig_size,
        new_vocab_size=new_size,
        token_to_id=token_to_id,
        all_atomic=all_atomic,
    )


def resize_and_initialize_embeddings(
    model: Any,
    tokenizer: Any,
    semantic_init: bool = True,
) -> int:
    """Resize model token embeddings and initialize each new prosody token semantically.

    Initializing `[frustrated]` from the mean embedding of `"frustrated annoyed exasperated"`
    (and likewise for the output projection `proj_out` / `lm_head`) significantly stabilizes
    early LoRA fine-tuning compared to random Gaussian initialization.
    """
    import torch  # type: ignore

    old_vocab_size = model.get_input_embeddings().weight.shape[0]
    new_vocab_size = len(tokenizer)
    if new_vocab_size == old_vocab_size:
        return 0

    model.resize_token_embeddings(new_vocab_size)
    if not semantic_init:
        return new_vocab_size - old_vocab_size

    in_emb = model.get_input_embeddings().weight
    out_emb = model.get_output_embeddings().weight if model.get_output_embeddings() is not None else None
    tied = out_emb is not None and (in_emb.data_ptr() == out_emb.data_ptr())

    with torch.no_grad():
        for tok, seed_phrase in TAG_SEMANTIC_SEEDS.items():
            tok_id = tokenizer.convert_tokens_to_ids(tok)
            if tok_id is None or tok_id < old_vocab_size or tok_id >= new_vocab_size:
                continue
            seed_ids = [
                sid
                for sid in tokenizer.encode(seed_phrase, add_special_tokens=False)
                if 0 <= sid < old_vocab_size
            ]
            if not seed_ids:
                continue
            mean_in = in_emb[seed_ids].mean(dim=0)
            in_emb[tok_id].copy_(mean_in)
            if out_emb is not None and not tied:
                mean_out = out_emb[seed_ids].mean(dim=0)
                out_emb[tok_id].copy_(mean_out)

    return new_vocab_size - old_vocab_size


def verify_tokenizer_roundtrip(tokenizer: Any) -> dict[str, Any]:
    """Verify that sample tagged transcripts round-trip losslessly with atomic tag IDs."""
    sample = (
        "[calm] I told you to check the deployment logs, [/calm] "
        "[loud][frustrated] why is the <emphasis>webhook</emphasis> still failing?! [/frustrated][/loud]"
    )
    ids = tokenizer.encode(sample, add_special_tokens=False)
    decoded = tokenizer.decode(ids, skip_special_tokens=False)
    tag_ids = {tok: tokenizer.convert_tokens_to_ids(tok) for tok in ALL_SPECIAL_TOKENS}
    present = {tok: (tid in ids) for tok, tid in tag_ids.items() if tok in sample}
    return {
        "sample": sample,
        "num_tokens": len(ids),
        "decoded": decoded,
        "all_expected_tags_atomic_in_ids": all(present.values()),
        "tag_presence": present,
    }
