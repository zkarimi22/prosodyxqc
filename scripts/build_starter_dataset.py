#!/usr/bin/env python3
"""Build a verified, ready-to-train starter ProsodyXQC dataset (real + synthetic + packed).

Combines:
1. Real expressive human speech from `ylacombe/expresso` (Meta AI)
2. Real clean neutral human speech from `openslr/librispeech_asr` (validation.clean)
3. Synthetic developer/LLM dictation speech via `edge-tts` + acoustic prosody DSP
4. Automated pseudo-labeling (speaker baseline -> acoustics -> SER -> tag splicing)
5. Multi-segment contrastive packing (for Whisper 30s mel-normalization loudness contrast)
6. Stratified train / val / test JSONL splits + full schema audit report
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prosodyxqc.audio.features import compute_speaker_baseline, extract_acoustic_features
from prosodyxqc.audio.io import TARGET_SAMPLE_RATE, load_audio
from prosodyxqc.pipeline.aligner import EnergyVADAligner
from prosodyxqc.pipeline.emotion import AcousticProsodyEmotionClassifier
from prosodyxqc.pipeline.hf_fetcher import (
    fetch_expresso_samples,
    fetch_librispeech_neutral_samples,
)
from prosodyxqc.pipeline.packer import pack_utterances
from prosodyxqc.pipeline.splicer import ProsodySplicer, SplicerConfig
from prosodyxqc.pipeline.synthetic import generate_synthetic_dictation_dataset
from prosodyxqc.schema.validator import audit_dataset_records


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _stratified_split(
    records: list[dict],
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
    seed: int = 42,
) -> tuple[list[dict], list[dict], list[dict]]:
    rng = np.random.default_rng(seed)
    buckets: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        key = f"{r.get('source', 'x')}|{r.get('intensity')}|{r.get('emotion')}"
        buckets[key].append(r)

    train, val, test = [], [], []
    for _, items in sorted(buckets.items()):
        idx = np.arange(len(items))
        rng.shuffle(idx)
        shuffled = [items[i] for i in idx]
        n = len(shuffled)
        if n == 1:
            train.extend(shuffled)
        elif n == 2:
            train.append(shuffled[0])
            test.append(shuffled[1])
        else:
            n_val = max(1, int(round(n * val_ratio)))
            n_test = max(1, int(round(n * (1.0 - train_ratio - val_ratio))))
            n_train = max(1, n - n_val - n_test)
            train.extend(shuffled[:n_train])
            val.extend(shuffled[n_train : n_train + n_val])
            test.extend(shuffled[n_train + n_val :])

    for split_name, grp in (("train", train), ("val", val), ("test", test)):
        for r in grp:
            r["split"] = split_name
    return train, val, test


def main() -> None:
    data_dir = ROOT / "data" / "processed"
    audio_dir = data_dir / "audio"
    reports_dir = ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    print("[1/5] Fetching real expressive human speech from ylacombe/expresso...")
    expresso_items = fetch_expresso_samples(
        output_dir=audio_dir / "expresso",
        styles=("whisper", "happy", "sad", "confused", "laughing", "enunciated", "default"),
        per_style=5,
        base_dir=ROOT,
    )
    print(f"      Fetched {len(expresso_items)} Expresso clips.")

    print("[2/5] Fetching real clean neutral speech from openslr/librispeech_asr...")
    libri_items = fetch_librispeech_neutral_samples(
        output_dir=audio_dir / "librispeech",
        num_samples=20,
        offset=0,
        base_dir=ROOT,
    )
    print(f"      Fetched {len(libri_items)} LibriSpeech neutral clips.")

    print("[3/5] Running automated pseudo-labeling on real human clips...")
    raw_real = expresso_items + libri_items
    # First pass: compute per-speaker acoustic baselines
    spk_feats = defaultdict(list)
    loaded_cache = {}
    for item in raw_real:
        wav, sr = load_audio(ROOT / item.audio_path, target_sr=TARGET_SAMPLE_RATE)
        loaded_cache[item.id] = (wav, sr)
        f = extract_acoustic_features(wav, sr=sr, text=item.plain_text)
        # Prefer default/neutral clips for speaker baseline when available
        if item.is_neutral_control or item.upstream_style in {"default", "neutral", "enunciated"}:
            spk_feats[item.speaker_id].append(f)

    # Fallback if a speaker only had expressive clips
    for item in raw_real:
        if not spk_feats[item.speaker_id]:
            wav, sr = loaded_cache[item.id]
            spk_feats[item.speaker_id].append(
                extract_acoustic_features(wav, sr=sr, text=item.plain_text)
            )

    baselines = {
        spk: compute_speaker_baseline(spk, feats) for spk, feats in spk_feats.items()
    }

    splicer = ProsodySplicer(
        aligner=EnergyVADAligner(),
        emotion_classifier=AcousticProsodyEmotionClassifier(),
        config=SplicerConfig(),
    )
    real_records: list[dict] = []
    for item in raw_real:
        wav, sr = loaded_cache[item.id]
        rec = splicer.label_utterance(
            sample_id=item.id,
            audio=wav,
            sr=sr,
            plain_text=item.plain_text,
            audio_path=item.audio_path,
            speaker_id=item.speaker_id,
            source=item.source,
            baseline=baselines.get(item.speaker_id),
            upstream_style=item.upstream_style,
            is_neutral_control=item.is_neutral_control,
        )
        real_records.append(rec.to_dict())
    print(f"      Pseudo-labeled {len(real_records)} real clips.")

    print("[4/5] Generating synthetic LLM-dictation speech (edge-tts + WordBoundary DSP)...")
    synth_records = generate_synthetic_dictation_dataset(
        output_dir=audio_dir / "synthetic",
        seed=42,
        base_dir=ROOT,
    )
    # Enrich synthetic records with extracted acoustic features for auditing
    for rec in synth_records:
        wav, sr = load_audio(ROOT / rec["audio_path"], target_sr=TARGET_SAMPLE_RATE)
        feats = extract_acoustic_features(wav, sr=sr, text=rec["plain_text"])
        rec["acoustic_features"] = feats.to_dict()
    print(f"      Generated {len(synth_records)} synthetic dictation clips.")

    print("[5/5] Packing multi-segment contrastive windows & writing splits...")
    all_single = real_records + synth_records
    packed_records = pack_utterances(
        all_single,
        output_audio_dir=audio_dir / "packed",
        max_window_sec=26.0,
        num_packed=24,
        seed=42,
        base_dir=ROOT,
    )
    print(f"      Created {len(packed_records)} packed contrastive clips.")

    all_records = all_single + packed_records
    train, val, test = _stratified_split(all_records, train_ratio=0.80, val_ratio=0.10, seed=42)

    _write_jsonl(data_dir / "train.jsonl", train)
    _write_jsonl(data_dir / "val.jsonl", val)
    _write_jsonl(data_dir / "test.jsonl", test)
    _write_jsonl(data_dir / "manifest.jsonl", train + val + test)

    audit = audit_dataset_records(train + val + test)
    audit_path = reports_dir / "dataset_audit.json"
    audit_path.write_text(json.dumps(audit.to_dict(), indent=2), encoding="utf-8")

    print("\n=== STARTER DATASET AUDIT SUMMARY ===")
    print(f"Total samples:      {audit.total_samples}")
    print(f"Valid schema:       {audit.valid_samples}/{audit.total_samples} (errors: {audit.invalid_samples})")
    print(f"Plain text matches: {audit.total_samples - audit.text_mismatch_count}/{audit.total_samples}")
    print(f"Neutral untagged:   {audit.neutral_untagged_samples} ({audit.neutral_ratio * 100:.1f}%)")
    print(f"Total duration:     {audit.total_duration_sec:.1f}s ({audit.total_duration_sec / 60:.2f} min)")
    print(f"Splits:             {audit.split_counts}")
    print(f"Sources:            {audit.source_counts}")
    print(f"Tag coverage:       {audit.tag_counts}")
    print(f"Missing tags:       {audit.missing_tags}")
    print(f"Audit written to:   {audit_path}")


if __name__ == "__main__":
    main()
