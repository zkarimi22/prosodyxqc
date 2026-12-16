"""PyTorch Dataset & Seq2Seq Data Collator for Prosody-Aware Whisper LoRA training."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import numpy as np

from prosodyxqc.audio.io import TARGET_SAMPLE_RATE, load_audio


def load_jsonl_manifest(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


class ProsodyWhisperDataset:
    """Lazy-loading PyTorch Dataset mapping JSONL manifests -> Whisper input_features + labels."""

    def __init__(
        self,
        manifest_path: str | Path,
        feature_extractor: Any,
        tokenizer: Any,
        project_root: str | Path = ".",
        max_audio_sec: float = 30.0,
        max_label_tokens: int = 448,
        gain_jitter_db: float = 0.0,
        is_train: bool = True,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.project_root = Path(project_root)
        self.feature_extractor = feature_extractor
        self.tokenizer = tokenizer
        self.max_audio_samples = int(max_audio_sec * TARGET_SAMPLE_RATE)
        self.max_label_tokens = max_label_tokens
        self.gain_jitter_db = gain_jitter_db if is_train else 0.0
        self.records = load_jsonl_manifest(self.manifest_path)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        audio_path = Path(rec["audio_path"])
        if not audio_path.is_absolute():
            audio_path = self.project_root / audio_path

        wav, sr = load_audio(audio_path, target_sr=TARGET_SAMPLE_RATE)
        if len(wav) > self.max_audio_samples:
            wav = wav[: self.max_audio_samples]

        # Optional mild microphone gain jitter (keeps loudness classes well separated)
        if self.gain_jitter_db > 0.0:
            delta_db = float(np.random.uniform(-self.gain_jitter_db, self.gain_jitter_db))
            wav = np.clip(wav * (10.0 ** (delta_db / 20.0)), -0.99, 0.99).astype(np.float32)

        inputs = self.feature_extractor(wav, sampling_rate=sr)
        input_features = inputs.input_features[0]

        tagged_text = str(rec["tagged_text"]).strip()
        labels = self.tokenizer(
            tagged_text,
            truncation=True,
            max_length=self.max_label_tokens,
        ).input_ids

        return {
            "input_features": input_features,
            "labels": labels,
        }


class DataCollatorSpeechSeq2SeqWithProsody:
    """Pad Whisper input_features and prosody-tagged decoder label IDs."""

    def __init__(
        self,
        processor: Any,
        decoder_start_token_id: int,
    ) -> None:
        self.processor = processor
        self.decoder_start_token_id = decoder_start_token_id

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        import torch  # type: ignore

        input_features = [{"input_features": f["input_features"]} for f in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")

        label_features = [{"input_ids": f["labels"]} for f in features]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")

        # Mask padding positions with -100 so CrossEntropyLoss ignores them
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)

        # Strip leading BOS if tokenizer prepended decoder_start_token_id (Whisper adds it internally)
        if (labels[:, 0] == self.decoder_start_token_id).all().cpu().item():
            labels = labels[:, 1:]

        batch["labels"] = labels
        return batch
