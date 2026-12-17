"""Merge trained ProsodyXQC LoRA adapters + resized special-token embeddings into standalone weights.

CRITICAL DETAIL:
Because ProsodyXQC registers 20 new atomic prosody tokens, the base Whisper model
must be resized BEFORE loading the PEFT adapter (`modules_to_save=["embed_tokens", "proj_out"]`)
so the trained special-token embeddings merge seamlessly into the standalone checkpoint.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def merge_whisper_lora_adapter(
    base_model_id: str,
    adapter_dir: str | Path,
    output_dir: str | Path,
    torch_dtype: str = "float16",
) -> Path:
    """Merge PEFT LoRA adapter + saved special-token embeddings into a standalone HF Whisper model."""
    import torch  # type: ignore
    from peft import PeftModel  # type: ignore
    from transformers import WhisperForConditionalGeneration, WhisperProcessor  # type: ignore

    adapter_path = Path(adapter_dir)
    if not adapter_path.exists():
        raise FileNotFoundError(
            f"LoRA adapter directory not found: {adapter_path}. "
            "Ensure `prosodyxqc train` completed successfully before running merge."
        )
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    dtype = dtype_map.get(torch_dtype, torch.float16)

    print(f"[ProsodyXQC] Loading processor & expanded tokenizer from {adapter_path}...")
    processor = WhisperProcessor.from_pretrained(str(adapter_path))

    print(f"[ProsodyXQC] Loading base model {base_model_id} and resizing embeddings to {len(processor.tokenizer)}...")
    base_model = WhisperForConditionalGeneration.from_pretrained(base_model_id, torch_dtype=dtype)
    base_model.resize_token_embeddings(len(processor.tokenizer))

    print(f"[ProsodyXQC] Attaching LoRA adapter from {adapter_path} and merging weights...")
    peft_model = PeftModel.from_pretrained(base_model, str(adapter_path))
    merged = peft_model.merge_and_unload()

    # Keep vocab_size & weight-tying metadata consistent with modules_to_save=[embed_tokens, proj_out]
    merged.config.vocab_size = len(processor.tokenizer)
    in_emb = merged.get_input_embeddings()
    out_emb = merged.get_output_embeddings()
    if in_emb is not None and out_emb is not None and in_emb.weight.data_ptr() != out_emb.weight.data_ptr():
        merged.config.tie_word_embeddings = False

    merged.save_pretrained(str(out_path), safe_serialization=True)
    processor.save_pretrained(str(out_path))
    print(f"[ProsodyXQC] Standalone merged model saved to {out_path}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge ProsodyXQC LoRA adapter into standalone HF model.")
    parser.add_argument("--base-model", default="openai/whisper-large-v3-turbo")
    parser.add_argument("--adapter-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("merged_model"))
    parser.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    args = parser.parse_args()
    merge_whisper_lora_adapter(args.base_model, args.adapter_dir, args.output_dir, args.dtype)


if __name__ == "__main__":
    main()
