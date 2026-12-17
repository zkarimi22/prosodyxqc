"""Dual Encoder+Decoder LoRA Fine-Tuning for `openai/whisper-large-v3-turbo`.

Key features:
- Registers all 20 ProsodyXQC inline tags as atomic special tokens.
- Resizes & semantically initializes new token embeddings (`embed_tokens` + `proj_out`).
- Applies LoRA adapters to BOTH the 32-layer Audio Encoder (so loudness, pitch,
  breathiness, and vocal effort are preserved) AND the 4-layer Text Decoder.
- Keeps `modules_to_save=["embed_tokens", "proj_out"]` trainable inside the adapter.
- Evaluates BOTH Plain WER AND Tag F1 + Neutral Hallucination Rate at every checkpoint,
  selecting the best checkpoint by `eval_combined_score = 0.55 * (1 - plain_wer) + 0.45 * tag_f1`.

Usage:
    python -m prosodyxqc.training.lora_whisper --config configs/whisper_turbo_lora.yaml
"""

from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from prosodyxqc.eval.metrics import evaluate_predictions
from prosodyxqc.training.dataset import DataCollatorSpeechSeq2SeqWithProsody, ProsodyWhisperDataset
from prosodyxqc.training.feature_extractor import build_whisper_feature_extractor
from prosodyxqc.training.tokenizer_utils import (
    register_prosody_tokens,
    resize_and_initialize_embeddings,
    verify_tokenizer_roundtrip,
)


def load_training_config(config_path: str | Path) -> dict[str, Any]:
    with Path(config_path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def train_whisper_lora(
    config_path: str | Path,
    project_root: str | Path = ".",
    max_steps_override: int = -1,
    output_dir_override: str | None = None,
) -> dict[str, Any]:
    """Run full dual encoder+decoder LoRA training on a CUDA/MPS/CPU device."""
    import torch  # type: ignore
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training  # type: ignore
    from transformers import (  # type: ignore
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
        WhisperForConditionalGeneration,
        WhisperProcessor,
        WhisperTokenizerFast,
    )

    cfg = load_training_config(config_path)
    model_cfg = cfg["model"]
    lora_cfg = cfg["lora"]
    data_cfg = cfg["data"]
    train_cfg = cfg["training"]

    root = Path(project_root).resolve()
    base_model_id = model_cfg["base_model_id"]
    output_dir = Path(output_dir_override or train_cfg["output_dir"])
    if not output_dir.is_absolute():
        output_dir = root / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[ProsodyXQC] Loading base model: {base_model_id}")
    feature_extractor = build_whisper_feature_extractor(
        base_model_id=base_model_id,
        preserve_gain_floor=bool(model_cfg.get("preserve_gain_floor", False)),
        reference_log_max=float(model_cfg.get("reference_log_max", 0.0)),
    )
    tokenizer = WhisperTokenizerFast.from_pretrained(
        base_model_id,
        language=model_cfg.get("language", "en"),
        task=model_cfg.get("task", "transcribe"),
    )

    tok_summary = register_prosody_tokens(tokenizer)
    roundtrip = verify_tokenizer_roundtrip(tokenizer)
    print(
        f"[ProsodyXQC] Registered {tok_summary.num_added} atomic prosody tokens "
        f"({tok_summary.original_vocab_size} -> {tok_summary.new_vocab_size}, "
        f"all_atomic={tok_summary.all_atomic})"
    )
    if not tok_summary.all_atomic or not roundtrip["all_expected_tags_atomic_in_ids"]:
        raise RuntimeError(f"Tokenizer atomic verification failed: {roundtrip}")

    processor = WhisperProcessor(feature_extractor=feature_extractor, tokenizer=tokenizer)

    load_kwargs: dict[str, Any] = {}
    if model_cfg.get("load_in_8bit", False):
        from transformers import BitsAndBytesConfig  # type: ignore

        load_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        load_kwargs["device_map"] = "auto"
    else:
        # Explicitly load in float32 (Whisper large-v3-turbo defaults to float16 in Transformers v5,
        # which breaks PyTorch AMP GradScaler with "Attempting to unscale FP16 gradients").
        # AMP fp16/bf16 still runs forward/backward on GPU Tensor Cores while keeping FP32 master weights.
        load_kwargs["torch_dtype"] = torch.float32

    model = WhisperForConditionalGeneration.from_pretrained(base_model_id, **load_kwargs)
    model.config.use_cache = False
    model.config.forced_decoder_ids = None
    model.generation_config.language = model_cfg.get("language", "en")
    model.generation_config.task = model_cfg.get("task", "transcribe")
    model.generation_config.forced_decoder_ids = None
    model.generation_config.suppress_tokens = []
    model.generation_config.use_cache = True

    added_embs = resize_and_initialize_embeddings(
        model,
        tokenizer,
        semantic_init=bool(model_cfg.get("semantic_init_special_tokens", True)),
    )
    print(f"[ProsodyXQC] Resized & initialized {added_embs} special-token embeddings.")

    if model_cfg.get("load_in_8bit", False):
        model = prepare_model_for_kbit_training(model)
    elif bool(train_cfg.get("gradient_checkpointing", True)):
        model.enable_input_require_grads()

    peft_config = LoraConfig(
        r=int(lora_cfg.get("r", 32)),
        lora_alpha=int(lora_cfg.get("lora_alpha", 64)),
        lora_dropout=float(lora_cfg.get("lora_dropout", 0.05)),
        bias=str(lora_cfg.get("bias", "none")),
        target_modules=list(lora_cfg["target_modules"]),
        modules_to_save=list(lora_cfg.get("modules_to_save", ["embed_tokens", "proj_out"])),
    )
    model = get_peft_model(model, peft_config)
    # Guarantee FP32 master weights on all trainable parameters for PyTorch AMP GradScaler
    for p in model.parameters():
        if p.requires_grad and p.dtype != torch.float32:
            p.data = p.data.to(torch.float32)

    # Freeze gradients on the original 51,866 pretrained Whisper vocabulary rows so ONLY
    # the 20 newly registered prosody token rows update (prevents English WER drift).
    orig_vocab = tok_summary.original_vocab_size
    if bool(model_cfg.get("freeze_original_vocab_rows", True)) and tok_summary.num_added > 0:
        masked_layers = 0
        for name, param in model.named_parameters():
            if (
                param.requires_grad
                and ("embed_tokens" in name or "proj_out" in name)
                and param.ndim == 2
                and param.shape[0] > orig_vocab
            ):
                def _make_mask_hook(n_orig: int):
                    def _hook(grad: Any) -> Any:
                        g = grad.clone()
                        g[:n_orig] = 0
                        return g
                    return _hook

                param.register_hook(_make_mask_hook(orig_vocab))
                masked_layers += 1
        print(
            f"[ProsodyXQC] Masked gradients on original {orig_vocab} vocab rows across "
            f"{masked_layers} embedding/head tensors (only {tok_summary.num_added} prosody tokens update)."
        )

    model.print_trainable_parameters()

    # Datasets
    train_ds = ProsodyWhisperDataset(
        manifest_path=root / data_cfg["train_manifest"],
        feature_extractor=feature_extractor,
        tokenizer=tokenizer,
        project_root=root,
        max_audio_sec=float(data_cfg.get("max_audio_sec", 30.0)),
        max_label_tokens=int(data_cfg.get("max_label_tokens", 448)),
        gain_jitter_db=float(data_cfg.get("enable_gain_jitter_db", 0.0)),
        is_train=True,
    )
    val_ds = ProsodyWhisperDataset(
        manifest_path=root / data_cfg["val_manifest"],
        feature_extractor=feature_extractor,
        tokenizer=tokenizer,
        project_root=root,
        max_audio_sec=float(data_cfg.get("max_audio_sec", 30.0)),
        max_label_tokens=int(data_cfg.get("max_label_tokens", 448)),
        gain_jitter_db=0.0,
        is_train=False,
    )
    print(f"[ProsodyXQC] Loaded train={len(train_ds)} samples, val={len(val_ds)} samples.")

    collator = DataCollatorSpeechSeq2SeqWithProsody(
        processor=processor,
        decoder_start_token_id=model.config.decoder_start_token_id,
    )

    def compute_metrics(eval_pred: Any) -> dict[str, float]:
        pred_ids = eval_pred.predictions
        label_ids = eval_pred.label_ids
        if isinstance(pred_ids, tuple):
            pred_ids = pred_ids[0]
        pred_ids = np.where(pred_ids != -100, pred_ids, tokenizer.pad_token_id)
        label_ids = np.where(label_ids != -100, label_ids, tokenizer.pad_token_id)

        # Keep prosody tags intact by decoding with skip_special_tokens=True ONLY for
        # Whisper's built-in special tokens (our AddedTokens have special=False!).
        pred_strs = tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
        ref_strs = tokenizer.batch_decode(label_ids, skip_special_tokens=True)

        report = evaluate_predictions(references=ref_strs, predictions=pred_strs)
        combined = max(0.0, 0.55 * (1.0 - min(1.0, report.plain_wer)) + 0.45 * report.tag_micro_f1)
        return {
            "plain_wer": round(report.plain_wer, 4),
            "tag_micro_f1": round(report.tag_micro_f1, 4),
            "tag_macro_f1": round(report.tag_macro_f1, 4),
            "emphasis_f1": round(report.emphasis_f1, 4),
            "neutral_hallucination_rate": round(report.neutral_hallucination_rate, 4),
            "grammar_validity_rate": round(report.grammar_validity_rate, 4),
            "combined_score": round(combined, 4),
        }

    # Require hardware-native bf16 (Ampere/Ada/Hopper SM >= 8.0 like L4/A100/3090/4090).
    # Turing GPUs (Colab T4, SM 7.5) emulate bf16 in software (~10x slower) so use native fp16 instead!
    has_native_bf16 = (
        torch.cuda.is_available()
        and torch.cuda.get_device_capability(0)[0] >= 8
        and torch.cuda.is_bf16_supported()
    )
    use_bf16 = bool(train_cfg.get("bf16", False)) and has_native_bf16
    use_fp16 = bool(train_cfg.get("fp16", False)) and torch.cuda.is_available() and not use_bf16
    print(f"[ProsodyXQC] Precision mode: bf16={use_bf16}, fp16={use_fp16} (native_bf16={has_native_bf16})")

    per_dev_bs = int(train_cfg.get("per_device_train_batch_size", 8))
    grad_accum = int(train_cfg.get("gradient_accumulation_steps", 4))
    num_epochs = float(train_cfg.get("num_train_epochs", 5))
    steps_per_epoch = max(1, len(train_ds) // max(1, per_dev_bs * grad_accum))
    est_total_steps = max_steps_override if max_steps_override > 0 else int(steps_per_epoch * num_epochs)

    eval_strategy = str(train_cfg.get("eval_strategy", "steps"))
    save_strategy = str(train_cfg.get("save_strategy", "steps"))
    eval_steps = int(train_cfg.get("eval_steps", 100))
    save_steps = int(train_cfg.get("save_steps", 100))
    logging_steps = int(train_cfg.get("logging_steps", 10))

    # Auto-adapt to epoch-level eval/save on small starter datasets so checkpoints & metrics always run
    if eval_strategy == "steps" and est_total_steps < eval_steps:
        print(
            f"[ProsodyXQC] Small dataset detected (~{est_total_steps} steps < eval_steps={eval_steps}); "
            "switching eval/save strategy to 'epoch'."
        )
        eval_strategy = "epoch"
        save_strategy = "epoch"
        logging_steps = max(1, min(logging_steps, steps_per_epoch))

    grad_ckpt = bool(train_cfg.get("gradient_checkpointing", True))
    warmup_val = float(train_cfg.get("warmup_ratio", 0.08))
    sig_params = inspect.signature(Seq2SeqTrainingArguments.__init__).parameters
    warmup_kwargs: dict[str, Any] = (
        {"warmup_ratio": warmup_val}
        if "warmup_ratio" in sig_params
        else {"warmup_steps": warmup_val}
    )

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=num_epochs,
        max_steps=max_steps_override,
        per_device_train_batch_size=per_dev_bs,
        per_device_eval_batch_size=int(train_cfg.get("per_device_eval_batch_size", 8)),
        gradient_accumulation_steps=grad_accum,
        learning_rate=float(train_cfg.get("learning_rate", 1.5e-4)),
        **warmup_kwargs,
        lr_scheduler_type=str(train_cfg.get("lr_scheduler_type", "cosine")),
        weight_decay=float(train_cfg.get("weight_decay", 0.01)),
        bf16=use_bf16,
        fp16=use_fp16,
        gradient_checkpointing=grad_ckpt,
        gradient_checkpointing_kwargs={"use_reentrant": False} if grad_ckpt else None,
        eval_strategy=eval_strategy,
        eval_steps=eval_steps if eval_strategy == "steps" else None,
        save_strategy=save_strategy,
        save_steps=save_steps if save_strategy == "steps" else None,
        save_total_limit=int(train_cfg.get("save_total_limit", 3)),
        logging_steps=logging_steps,
        generation_max_length=int(train_cfg.get("generation_max_length", 256)),
        predict_with_generate=bool(train_cfg.get("predict_with_generate", True)),
        load_best_model_at_end=bool(train_cfg.get("load_best_model_at_end", True)),
        metric_for_best_model=str(train_cfg.get("metric_for_best_model", "eval_combined_score")),
        greater_is_better=bool(train_cfg.get("greater_is_better", True)),
        dataloader_num_workers=int(train_cfg.get("dataloader_num_workers", 2)),
        remove_unused_columns=False,
        label_names=["labels"],
        seed=int(train_cfg.get("seed", 42)),
        report_to=list(train_cfg.get("report_to", ["tensorboard"])),
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
        processing_class=processor,
        compute_metrics=compute_metrics,
    )

    train_result = trainer.train()
    eval_metrics = trainer.evaluate()

    # Save LoRA adapter + updated tokenizer + processor + training summary
    adapter_dir = output_dir / "final_adapter"
    model.save_pretrained(str(adapter_dir))
    processor.save_pretrained(str(adapter_dir))

    summary = {
        "base_model_id": base_model_id,
        "adapter_dir": str(adapter_dir),
        "train_metrics": train_result.metrics,
        "eval_metrics": eval_metrics,
        "token_registration": {
            "num_added": tok_summary.num_added,
            "new_vocab_size": tok_summary.new_vocab_size,
        },
    }
    (output_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[ProsodyXQC] Training complete! Saved adapter + processor to {adapter_dir}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune Whisper large-v3-turbo with dual LoRA for Prosody-STT.")
    parser.add_argument("--config", type=Path, default=Path("configs/whisper_turbo_lora.yaml"))
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--max-steps", type=int, default=-1, help="Optional max_steps override for quick smoke runs.")
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()
    train_whisper_lora(
        config_path=args.config,
        project_root=args.project_root,
        max_steps_override=args.max_steps,
        output_dir_override=args.output_dir,
    )


if __name__ == "__main__":
    main()
