#!/usr/bin/env python3
"""Cloud-scale dataset builder for full LoRA fine-tuning (10-40+ hours of speech).

Run on your GPU machine (RunPod / Modal / Lambda / Colab) with `requirements-label.txt`
installed so WhisperX/Faster-Whisper forced alignment and `emotion2vec_plus_large`
SER run at GPU speed across full Expresso, RAVDESS, LibriSpeech, and synthetic mixes.

Usage:
    python scripts/build_full_dataset.py \
        --expresso-limit 4000 \
        --librispeech-limit 2000 \
        --packed-count 1500 \
        --aligner faster_whisper \
        --emotion-backend emotion2vec \
        --out-dir data/full_processed
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prosodyxqc.audio.features import compute_speaker_baseline, extract_acoustic_features
from prosodyxqc.audio.io import TARGET_SAMPLE_RATE, load_audio, save_audio
from prosodyxqc.pipeline.aligner import create_aligner
from prosodyxqc.pipeline.emotion import create_emotion_classifier
from prosodyxqc.pipeline.packer import pack_utterances
from prosodyxqc.pipeline.splicer import ProsodySplicer, SplicerConfig
from prosodyxqc.pipeline.synthetic import generate_synthetic_dictation_dataset
from prosodyxqc.schema.validator import audit_dataset_records


def _stream_hf_expresso(audio_dir: Path, limit: int, base_dir: Path) -> list[dict]:
    from datasets import Audio, load_dataset  # type: ignore

    ds = load_dataset("ylacombe/expresso", "read", split="train", streaming=True)
    ds = ds.cast_column("audio", Audio(sampling_rate=TARGET_SAMPLE_RATE))
    audio_dir.mkdir(parents=True, exist_ok=True)
    items = []
    for i, row in enumerate(ds):
        if i >= limit:
            break
        arr = np.asarray(row["audio"]["array"], dtype=np.float32)
        dur = len(arr) / float(TARGET_SAMPLE_RATE)
        if dur < 0.4 or dur > 25.0:
            continue
        cid = str(row.get("id", f"exp_{i:06d}")).replace("/", "_")
        out_wav = audio_dir / f"{cid}.wav"
        save_audio(out_wav, arr, sr=TARGET_SAMPLE_RATE)
        style = str(row.get("style", "default"))
        items.append(
            {
                "id": cid,
                "audio_path": str(out_wav.relative_to(base_dir)),
                "plain_text": str(row["text"]).strip(),
                "speaker_id": f"expresso_{row.get('speaker_id', 'ex')}",
                "source": "ylacombe/expresso",
                "upstream_style": style,
                "is_neutral_control": style == "default",
            }
        )
    return items


def _stream_hf_librispeech(audio_dir: Path, limit: int, base_dir: Path) -> list[dict]:
    from datasets import Audio, load_dataset  # type: ignore

    ds = load_dataset("openslr/librispeech_asr", "clean", split="train.100", streaming=True)
    ds = ds.cast_column("audio", Audio(sampling_rate=TARGET_SAMPLE_RATE))
    audio_dir.mkdir(parents=True, exist_ok=True)
    items = []
    for i, row in enumerate(ds):
        if i >= limit:
            break
        arr = np.asarray(row["audio"]["array"], dtype=np.float32)
        dur = len(arr) / float(TARGET_SAMPLE_RATE)
        if dur < 0.5 or dur > 25.0:
            continue
        raw_t = str(row["text"]).strip()
        if not raw_t:
            continue
        text = raw_t[0].upper() + raw_t[1:].lower()
        cid = f"libri_{str(row.get('id', i)).replace('/', '_')}"
        out_wav = audio_dir / f"{cid}.wav"
        save_audio(out_wav, arr, sr=TARGET_SAMPLE_RATE)
        items.append(
            {
                "id": cid,
                "audio_path": str(out_wav.relative_to(base_dir)),
                "plain_text": text,
                "speaker_id": f"libri_{row.get('speaker_id', 'spk')}",
                "source": "openslr/librispeech_asr",
                "upstream_style": "neutral",
                "is_neutral_control": True,
            }
        )
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description="Build full-scale ProsodyXQC dataset on GPU.")
    parser.add_argument("--expresso-limit", type=int, default=4000)
    parser.add_argument("--librispeech-limit", type=int, default=2000)
    parser.add_argument("--packed-count", type=int, default=1500)
    parser.add_argument("--aligner", default="auto", choices=["auto", "whisperx", "faster_whisper", "energy_vad"])
    parser.add_argument("--emotion-backend", default="auto", choices=["auto", "emotion2vec", "acoustic"])
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data" / "full_processed")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    audio_dir = args.out_dir / "audio"
    print(f"Streaming up to {args.expresso_limit} Expresso + {args.librispeech_limit} LibriSpeech clips...")
    raw_items = _stream_hf_expresso(audio_dir / "expresso", args.expresso_limit, ROOT)
    raw_items += _stream_hf_librispeech(audio_dir / "librispeech", args.librispeech_limit, ROOT)

    print("Computing per-speaker acoustic baselines...")
    spk_feats = defaultdict(list)
    for item in raw_items:
        wav, sr = load_audio(ROOT / item["audio_path"], target_sr=TARGET_SAMPLE_RATE)
        f = extract_acoustic_features(wav, sr=sr, text=item["plain_text"])
        if item["is_neutral_control"] or item["upstream_style"] in {"default", "neutral"}:
            spk_feats[item["speaker_id"]].append(f)
    baselines = {spk: compute_speaker_baseline(spk, flist) for spk, flist in spk_feats.items()}

    aligner = create_aligner(backend=args.aligner)
    emo_clf = create_emotion_classifier(backend=args.emotion_backend)
    splicer = ProsodySplicer(aligner=aligner, emotion_classifier=emo_clf, config=SplicerConfig())

    labeled: list[dict] = []
    for item in raw_items:
        wav, sr = load_audio(ROOT / item["audio_path"], target_sr=TARGET_SAMPLE_RATE)
        rec = splicer.label_utterance(
            sample_id=item["id"],
            audio=wav,
            sr=sr,
            plain_text=item["plain_text"],
            audio_path=item["audio_path"],
            speaker_id=item["speaker_id"],
            source=item["source"],
            baseline=baselines.get(item["speaker_id"]),
            upstream_style=item["upstream_style"],
            is_neutral_control=item["is_neutral_control"],
        )
        labeled.append(rec.to_dict())

    print("Generating synthetic dictation clips...")
    synth = generate_synthetic_dictation_dataset(audio_dir / "synthetic", seed=args.seed, base_dir=ROOT)
    all_single = labeled + synth

    print(f"Packing {args.packed_count} multi-segment contrastive windows...")
    packed = pack_utterances(
        all_single,
        output_audio_dir=audio_dir / "packed",
        num_packed=args.packed_count,
        seed=args.seed,
        base_dir=ROOT,
    )
    all_records = all_single + packed

    rng = np.random.default_rng(args.seed)
    idx = np.arange(len(all_records))
    rng.shuffle(idx)
    shuffled = [all_records[i] for i in idx]
    n = len(shuffled)
    n_train = int(n * 0.85)
    n_val = int(n * 0.075)
    splits = {
        "train": shuffled[:n_train],
        "val": shuffled[n_train : n_train + n_val],
        "test": shuffled[n_train + n_val :],
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        for r in rows:
            r["split"] = name
        with (args.out_dir / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    audit = audit_dataset_records(shuffled)
    (args.out_dir / "dataset_audit.json").write_text(json.dumps(audit.to_dict(), indent=2))
    print(f"Done! {audit.total_samples} samples ({audit.total_duration_sec/3600:.2f} hrs) written to {args.out_dir}")


if __name__ == "__main__":
    main()
