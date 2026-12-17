"""Secondary Track: Audio-LLM LoRA Fine-Tuning for `Qwen/Qwen2-Audio-7B-Instruct`.

Adapts BOTH the Whisper-derived audio encoder tower and the Qwen2 LLM decoder
using QLoRA / bf16 LoRA with registered ProsodyXQC atomic special tokens.

Usage:
    python -m prosodyxqc.training.lora_qwen2_audio --config configs/qwen2_audio_lora.yaml
"""

from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path
from typing import Any

import yaml

from prosodyxqc.audio.io import TARGET_SAMPLE_RATE, load_audio
from prosodyxqc.training.dataset import load_jsonl_manifest
from prosodyxqc.training.tokenizer_utils import (
    register_prosody_tokens,
    resize_and_initialize_embeddings,
)


def train_qwen2_audio_lora(
    config_path: str | Path,
    project_root: str | Path = ".",
) -> dict[str, Any]:
    """Run LoRA / QLoRA fine-tuning on Qwen2-Audio-7B-Instruct."""
    import torch  # type: ignore
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training  # type: ignore
    from transformers import (  # type: ignore
        AutoProcessor,
        BitsAndBytesConfig,
        Qwen2AudioForConditionalGeneration,
        Trainer,
        TrainingArguments,
    )

    with Path(config_path).open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    root = Path(project_root).resolve()
    model_cfg = cfg["model"]
    lora_cfg = cfg["lora"]
    data_cfg = cfg["data"]
    train_cfg = cfg["training"]

    base_model_id = model_cfg["base_model_id"]
    system_prompt = model_cfg["system_prompt"]
    output_dir = root / train_cfg["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)

    processor = AutoProcessor.from_pretrained(base_model_id)
    tok_summary = register_prosody_tokens(processor.tokenizer)
    print(f"[Qwen2-Audio] Registered {tok_summary.num_added} atomic prosody tokens.")

    quant_cfg = None
    if model_cfg.get("load_in_4bit", True):
        quant_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

    model = Qwen2AudioForConditionalGeneration.from_pretrained(
        base_model_id,
        quantization_config=quant_cfg,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )
    model.config.use_cache = False
    resize_and_initialize_embeddings(
        model,
        processor.tokenizer,
        semantic_init=bool(model_cfg.get("semantic_init_special_tokens", True)),
    )

    if quant_cfg is not None:
        model = prepare_model_for_kbit_training(model)

    peft_config = LoraConfig(
        r=int(lora_cfg.get("r", 16)),
        lora_alpha=int(lora_cfg.get("lora_alpha", 32)),
        lora_dropout=float(lora_cfg.get("lora_dropout", 0.05)),
        bias="none",
        target_modules=list(lora_cfg["target_modules"]),
        modules_to_save=list(lora_cfg.get("modules_to_save", ["embed_tokens", "lm_head"])),
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    train_rows = load_jsonl_manifest(root / data_cfg["train_manifest"])
    val_rows = load_jsonl_manifest(root / data_cfg["val_manifest"])

    class Qwen2AudioProsodyCollator:
        def __call__(self, batch: list[dict[str, Any]]) -> dict[str, Any]:
            texts: list[str] = []
            audios: list[Any] = []
            prompt_lens: list[int] = []

            for rec in batch:
                audio_p = Path(rec["audio_path"])
                if not audio_p.is_absolute():
                    audio_p = root / audio_p
                wav, _ = load_audio(audio_p, target_sr=TARGET_SAMPLE_RATE)
                audios.append(wav)

                conv_prompt = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": [{"type": "audio", "audio_url": str(audio_p)}]},
                ]
                conv_full = conv_prompt + [
                    {"role": "assistant", "content": str(rec["tagged_text"]).strip()}
                ]
                prompt_str = processor.apply_chat_template(
                    conv_prompt, add_generation_prompt=True, tokenize=False
                )
                full_str = processor.apply_chat_template(
                    conv_full, add_generation_prompt=False, tokenize=False
                )
                texts.append(full_str)
                prompt_lens.append(len(processor.tokenizer(prompt_str, add_special_tokens=False).input_ids))

            model_inputs = processor(
                text=texts,
                audios=audios,
                sampling_rate=TARGET_SAMPLE_RATE,
                return_tensors="pt",
                padding=True,
            )
            labels = model_inputs["input_ids"].clone()
            for i, p_len in enumerate(prompt_lens):
                labels[i, :p_len] = -100
            labels[model_inputs["attention_mask"] == 0] = -100
            model_inputs["labels"] = labels
            return model_inputs

    warmup_val = float(train_cfg.get("warmup_ratio", 0.06))
    sig_params = inspect.signature(TrainingArguments.__init__).parameters
    warmup_kwargs: dict[str, Any] = (
        {"warmup_ratio": warmup_val}
        if "warmup_ratio" in sig_params
        else {"warmup_steps": warmup_val}
    )

    args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=float(train_cfg.get("num_train_epochs", 3)),
        per_device_train_batch_size=int(train_cfg.get("per_device_train_batch_size", 2)),
        per_device_eval_batch_size=int(train_cfg.get("per_device_eval_batch_size", 2)),
        gradient_accumulation_steps=int(train_cfg.get("gradient_accumulation_steps", 8)),
        learning_rate=float(train_cfg.get("learning_rate", 1.0e-4)),
        **warmup_kwargs,
        lr_scheduler_type="cosine",
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        eval_strategy="steps",
        eval_steps=int(train_cfg.get("eval_steps", 100)),
        save_steps=int(train_cfg.get("save_steps", 100)),
        logging_steps=int(train_cfg.get("logging_steps", 10)),
        remove_unused_columns=False,
        seed=int(train_cfg.get("seed", 42)),
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_rows,
        eval_dataset=val_rows,
        data_collator=Qwen2AudioProsodyCollator(),
    )
    res = trainer.train()
    adapter_dir = output_dir / "final_adapter"
    model.save_pretrained(str(adapter_dir))
    processor.save_pretrained(str(adapter_dir))
    summary = {"base_model_id": base_model_id, "adapter_dir": str(adapter_dir), "metrics": res.metrics}
    (output_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="LoRA fine-tuning for Qwen2-Audio-7B-Instruct.")
    parser.add_argument("--config", type=Path, default=Path("configs/qwen2_audio_lora.yaml"))
    parser.add_argument("--project-root", type=Path, default=Path("."))
    args = parser.parse_args()
    train_qwen2_audio_lora(args.config, args.project_root)


if __name__ == "__main__":
    main()
