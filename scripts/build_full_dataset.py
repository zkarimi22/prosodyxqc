#!/usr/bin/env python3
"""Cloud-scale dataset builder for full LoRA fine-tuning (10-40+ hours of speech).

Uses `Audio(decode=False)` + soundfile/ffmpeg decoding so it never breaks on
`datasets 4.x` torchcodec or Colab PyAV mismatches, shuffles Expresso across all
speakers/styles, synthesizes multi-voice LLM dictation clips, and packs
multi-segment contrastive loudness windows.

Usage:
    python scripts/build_full_dataset.py \
        --expresso-limit 3000 \
        --librispeech-limit 1500 \
        --packed-count 1000 \
        --aligner energy_vad \
        --emotion-backend acoustic \
        --out-dir data/full_processed
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prosodyxqc.audio.features import compute_speaker_baseline, extract_acoustic_features
from prosodyxqc.audio.io import TARGET_SAMPLE_RATE, load_audio, resample_audio, save_audio
from prosodyxqc.pipeline.aligner import create_aligner
from prosodyxqc.pipeline.emotion import create_emotion_classifier
from prosodyxqc.pipeline.packer import pack_utterances
from prosodyxqc.pipeline.splicer import ProsodySplicer, SplicerConfig
from prosodyxqc.pipeline.synthetic import DEFAULT_VOICES, generate_synthetic_dictation_dataset
from prosodyxqc.schema.validator import audit_dataset_records


def _decode_hf_audio_dict(audio_obj: dict) -> np.ndarray:
    """Decode HF Audio(decode=False) payload safely without torchcodec/PyAV."""
    if "array" in audio_obj and audio_obj["array"] is not None:
        arr = np.asarray(audio_obj["array"], dtype=np.float32)
        sr = int(audio_obj.get("sampling_rate", TARGET_SAMPLE_RATE))
        if arr.ndim > 1:
            arr = np.mean(arr, axis=-1, dtype=np.float32)
        return resample_audio(arr, sr, TARGET_SAMPLE_RATE)

    raw_bytes = audio_obj.get("bytes")
    if raw_bytes:
        try:
            arr, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
            if arr.ndim > 1:
                arr = np.mean(arr, axis=-1, dtype=np.float32)
            return resample_audio(arr, int(sr), TARGET_SAMPLE_RATE)
        except Exception:
            suffix = Path(str(audio_obj.get("path") or "clip.wav")).suffix or ".wav"
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as tmp:
                tmp.write(raw_bytes)
                tmp.flush()
                arr, _ = load_audio(tmp.name, target_sr=TARGET_SAMPLE_RATE)
                return arr

    path_str = audio_obj.get("path")
    if path_str and Path(path_str).exists():
        arr, _ = load_audio(path_str, target_sr=TARGET_SAMPLE_RATE)
        return arr

    raise ValueError(f"Unsupported HF audio dict keys: {list(audio_obj.keys())}")


def _stream_hf_expresso(audio_dir: Path, limit: int, base_dir: Path, seed: int = 42) -> list[dict]:
    from datasets import Audio, load_dataset  # type: ignore

    ds = load_dataset("ylacombe/expresso", "read", split="train", streaming=True)
    ds = ds.cast_column("audio", Audio(decode=False))
    # Shuffle streaming buffer so all 4 speakers & all expressive styles are represented
    ds = ds.shuffle(seed=seed, buffer_size=1000)
    audio_dir.mkdir(parents=True, exist_ok=True)
    items: list[dict] = []
    for i, row in enumerate(ds):
        if len(items) >= limit:
            break
        try:
            arr = _decode_hf_audio_dict(row["audio"])
        except Exception:
            continue
        dur = len(arr) / float(TARGET_SAMPLE_RATE)
        if dur < 0.4 or dur > 25.0:
            continue
        text = str(row.get("text", "")).strip()
        if not text:
            continue
        cid = str(row.get("id", f"exp_{i:06d}")).replace("/", "_")
        out_wav = audio_dir / f"{cid}.wav"
        save_audio(out_wav, arr, sr=TARGET_SAMPLE_RATE)
        style = str(row.get("style", "default"))
        rel_p = str(out_wav.relative_to(base_dir)) if out_wav.is_relative_to(base_dir) else str(out_wav)
        items.append(
            {
                "id": cid,
                "audio_path": rel_p,
                "plain_text": text,
                "speaker_id": f"expresso_{row.get('speaker_id', 'ex')}",
                "source": "ylacombe/expresso",
                "upstream_style": style,
                "is_neutral_control": style == "default",
            }
        )
        if len(items) % 500 == 0:
            print(f"      [Expresso] {len(items)}/{limit} clips saved...")
    return items


def _stream_hf_librispeech(audio_dir: Path, limit: int, base_dir: Path, seed: int = 42) -> list[dict]:
    from datasets import Audio, load_dataset  # type: ignore

    ds = load_dataset("openslr/librispeech_asr", "clean", split="train.100", streaming=True)
    ds = ds.cast_column("audio", Audio(decode=False))
    ds = ds.shuffle(seed=seed, buffer_size=500)
    audio_dir.mkdir(parents=True, exist_ok=True)
    items: list[dict] = []
    for i, row in enumerate(ds):
        if len(items) >= limit:
            break
        try:
            arr = _decode_hf_audio_dict(row["audio"])
        except Exception:
            continue
        dur = len(arr) / float(TARGET_SAMPLE_RATE)
        if dur < 0.5 or dur > 25.0:
            continue
        raw_t = str(row.get("text", "")).strip()
        if not raw_t:
            continue
        text = raw_t[0].upper() + raw_t[1:].lower()
        cid = f"libri_{str(row.get('id', i)).replace('/', '_')}"
        out_wav = audio_dir / f"{cid}.wav"
        save_audio(out_wav, arr, sr=TARGET_SAMPLE_RATE)
        rel_p = str(out_wav.relative_to(base_dir)) if out_wav.is_relative_to(base_dir) else str(out_wav)
        items.append(
            {
                "id": cid,
                "audio_path": rel_p,
                "plain_text": text,
                "speaker_id": f"libri_{row.get('speaker_id', 'spk')}",
                "source": "openslr/librispeech_asr",
                "upstream_style": "neutral",
                "is_neutral_control": True,
            }
        )
        if len(items) % 500 == 0:
            print(f"      [LibriSpeech] {len(items)}/{limit} clips saved...")
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description="Build full-scale ProsodyXQC dataset on GPU.")
    parser.add_argument("--expresso-limit", type=int, default=3000)
    parser.add_argument("--librispeech-limit", type=int, default=1500)
    parser.add_argument("--packed-count", type=int, default=1000)
    parser.add_argument("--synth-passes", type=int, default=4, help="Multi-voice synthetic dictation passes (73 clips/pass)")
    parser.add_argument("--aligner", default="energy_vad", choices=["auto", "whisperx", "faster_whisper", "energy_vad"])
    parser.add_argument("--emotion-backend", default="acoustic", choices=["auto", "emotion2vec", "acoustic"])
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data" / "full_processed")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.out_dir = args.out_dir.resolve()

    audio_dir = args.out_dir / "audio"
    print(f"[1/5] Streaming up to {args.expresso_limit} Expresso + {args.librispeech_limit} LibriSpeech clips...")
    raw_items = _stream_hf_expresso(audio_dir / "expresso", args.expresso_limit, ROOT, seed=args.seed)
    raw_items += _stream_hf_librispeech(audio_dir / "librispeech", args.librispeech_limit, ROOT, seed=args.seed)
    print(f"      Saved {len(raw_items)} real human clips.")

    print("[2/5] Computing per-speaker acoustic baselines...")
    spk_feats = defaultdict(list)
    for item in raw_items:
        wav, sr = load_audio(ROOT / item["audio_path"], target_sr=TARGET_SAMPLE_RATE)
        f = extract_acoustic_features(wav, sr=sr, text=item["plain_text"])
        if item["is_neutral_control"] or item["upstream_style"] in {"default", "neutral"}:
            spk_feats[item["speaker_id"]].append(f)
    for item in raw_items:
        if not spk_feats[item["speaker_id"]]:
            wav, sr = load_audio(ROOT / item["audio_path"], target_sr=TARGET_SAMPLE_RATE)
            spk_feats[item["speaker_id"]].append(
                extract_acoustic_features(wav, sr=sr, text=item["plain_text"])
            )
    baselines = {spk: compute_speaker_baseline(spk, flist) for spk, flist in spk_feats.items()}

    print(f"[3/5] Running automated pseudo-labeling (aligner={args.aligner}, emotion={args.emotion_backend})...")
    aligner = create_aligner(backend=args.aligner)
    emo_clf = create_emotion_classifier(backend=args.emotion_backend)
    splicer = ProsodySplicer(aligner=aligner, emotion_classifier=emo_clf, config=SplicerConfig())

    labeled: list[dict] = []
    for idx, item in enumerate(raw_items):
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
        if (idx + 1) % 1000 == 0:
            print(f"      Labeled {idx + 1}/{len(raw_items)} real clips...")

    print(f"[4/5] Generating multi-voice synthetic LLM-dictation clips ({args.synth_passes} passes)...")
    synth_all: list[dict] = []
    for p_idx in range(args.synth_passes):
        rotated_voices = DEFAULT_VOICES[p_idx % len(DEFAULT_VOICES) :] + DEFAULT_VOICES[: p_idx % len(DEFAULT_VOICES)]
        batch = generate_synthetic_dictation_dataset(
            audio_dir / f"synthetic_p{p_idx}",
            voices=rotated_voices,
            seed=args.seed + p_idx * 100,
            base_dir=ROOT,
        )
        for r in batch:
            r["id"] = f"{r['id']}_p{p_idx}"
        synth_all.extend(batch)
    print(f"      Generated {len(synth_all)} synthetic dictation clips.")

    all_single = labeled + synth_all
    print(f"[5/5] Packing {args.packed_count} multi-segment contrastive windows...")
    packed = pack_utterances(
        all_single,
        output_audio_dir=audio_dir / "packed",
        num_packed=args.packed_count,
        seed=args.seed,
        base_dir=ROOT,
    )
    all_records = all_single + packed

    rng = np.random.default_rng(args.seed)
    idx_arr = np.arange(len(all_records))
    rng.shuffle(idx_arr)
    shuffled = [all_records[i] for i in idx_arr]
    n = len(shuffled)
    n_train = int(n * 0.88)
    n_val = int(n * 0.06)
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
    with (args.out_dir / "manifest.jsonl").open("w", encoding="utf-8") as f:
        for r in shuffled:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    audit = audit_dataset_records(shuffled)
    (args.out_dir / "dataset_audit.json").write_text(json.dumps(audit.to_dict(), indent=2), encoding="utf-8")
    print(
        f"Done! {audit.total_samples} samples ({audit.total_duration_sec / 3600:.2f} hrs), "
        f"valid={audit.valid_samples}/{audit.total_samples}, tags={audit.tag_counts}"
    )


if __name__ == "__main__":
    main()
