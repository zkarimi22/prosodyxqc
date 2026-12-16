"""Multi-segment utterance packer for Whisper 30s contrastive loudness windows.

WHY THIS MATTERS:
Whisper's default WhisperFeatureExtractor normalizes each 30-second log-mel
spectrogram relative to its own maximum (`max - 8.0`). Packing 2-3 segments with
contrasting intensities (e.g., `[calm]` + `[loud][frustrated]`, or `[whisper]` +
neutral) into a single audio file WITHOUT re-normalizing per segment preserves
true relative dB contrast inside the exact same Whisper mel window — enabling
strong loudness discrimination with 100% CTranslate2 / Faster-Whisper compatibility.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np

from prosodyxqc.audio.io import TARGET_SAMPLE_RATE, load_audio, save_audio
from prosodyxqc.schema.tags import canonicalize_tagged_text, render_segment_tags, validate_tagged_text


def pack_utterances(
    records: Sequence[dict[str, Any]],
    output_audio_dir: Path,
    max_window_sec: float = 26.0,
    pause_range_sec: tuple[float, float] = (0.35, 0.70),
    num_packed: int = 30,
    seed: int = 42,
    base_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Create multi-segment contrastive packed utterances from single-segment records.

    Prioritizes pairing low/neutral intensity clips with loud/shout/emotional clips
    so Whisper sees direct within-window prosodic transitions (and upgrades a neutral
    lead-in before loud/shout/angry to `[calm]` when acoustically contrastive).
    """
    output_audio_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    low_or_neutral = [
        r for r in records if r.get("intensity") in {None, "calm", "whisper"} and r.get("emotion") in {None, "sad"}
    ]
    high_energy = [
        r for r in records if r.get("intensity") in {"loud", "shout"} or r.get("emotion") in {"angry", "frustrated", "excited", "urgent"}
    ]

    if not low_or_neutral or not high_energy:
        return []

    packed_records: list[dict[str, Any]] = []
    for idx in range(num_packed):
        # Alternate between 2-segment and 3-segment contrastive transitions
        n_segs = 2 if idx % 3 != 0 else 3
        chosen: list[dict[str, Any]] = []
        used_ids: set[str] = set()

        # First segment: calm/whisper/neutral lead-in
        first = low_or_neutral[int(rng.integers(0, len(low_or_neutral)))]
        chosen.append(first)
        used_ids.add(str(first["id"]))

        # Second segment: high-energy contrast
        second = high_energy[int(rng.integers(0, len(high_energy)))]
        if str(second["id"]) not in used_ids:
            chosen.append(second)
            used_ids.add(str(second["id"]))

        # Optional third segment: return to whisper/calm or another emotion
        if n_segs == 3:
            pool = low_or_neutral if idx % 2 == 0 else high_energy
            third = pool[int(rng.integers(0, len(pool)))]
            if str(third["id"]) not in used_ids:
                chosen.append(third)

        waveforms: list[np.ndarray] = []
        tagged_parts: list[str] = []
        plain_parts: list[str] = []
        total_sec = 0.0
        component_ids: list[str] = []

        for seg_i, rec in enumerate(chosen):
            audio_p = Path(rec["audio_path"])
            if not audio_p.is_absolute() and base_dir is not None:
                audio_p = base_dir / audio_p
            if not audio_p.exists():
                continue
            wav, sr = load_audio(audio_p, target_sr=TARGET_SAMPLE_RATE)
            dur = len(wav) / float(sr)
            if total_sec + dur > max_window_sec and waveforms:
                break

            if waveforms:
                pause_s = float(rng.uniform(*pause_range_sec))
                # Very low-level room floor noise in pause instead of dead digital zero
                pause_samples = int(pause_s * sr)
                pause = (rng.standard_normal(pause_samples) * 1e-4).astype(np.float32)
                waveforms.append(pause)
                total_sec += pause_s

            waveforms.append(wav)
            total_sec += dur
            component_ids.append(str(rec["id"]))

            seg_tagged = str(rec["tagged_text"]).strip()
            # If first segment is neutral untagged and followed by loud/shout/angry/frustrated,
            # optionally wrap lead-in with [calm] for contrastive training coverage.
            if (
                seg_i == 0
                and rec.get("intensity") is None
                and rec.get("emotion") is None
                and len(chosen) >= 2
                and (chosen[1].get("intensity") in {"loud", "shout"} or chosen[1].get("emotion") in {"angry", "frustrated"})
                and (idx % 2 == 0)
            ):
                seg_tagged = render_segment_tags(str(rec["plain_text"]), intensity="calm")

            tagged_parts.append(seg_tagged)
            plain_parts.append(str(rec["plain_text"]).strip())

        if len(component_ids) < 2:
            continue

        combined_wav = np.concatenate(waveforms, axis=0)
        packed_id = f"packed_{idx:04d}"
        out_wav = output_audio_dir / f"{packed_id}.wav"
        save_audio(out_wav, combined_wav, sr=TARGET_SAMPLE_RATE)

        combined_tagged = canonicalize_tagged_text(" ".join(tagged_parts), close_order="lifo")
        combined_plain = " ".join(plain_parts)
        val = validate_tagged_text(combined_tagged, strict_lifo=True)

        rel_audio_path = (
            str(out_wav.relative_to(base_dir))
            if (base_dir is not None and out_wav.is_relative_to(base_dir))
            else str(out_wav)
        )
        packed_records.append(
            {
                "id": packed_id,
                "audio_path": rel_audio_path,
                "plain_text": combined_plain,
                "tagged_text": combined_tagged,
                "speaker_id": f"packed_{chosen[0].get('speaker_id', 'mix')}",
                "source": "packed_contrastive",
                "duration_sec": round(len(combined_wav) / float(TARGET_SAMPLE_RATE), 3),
                "intensity": "multi",
                "emotion": "multi",
                "emphasized_words": [],
                "component_ids": component_ids,
                "schema_valid": val.is_valid,
            }
        )

    return packed_records
