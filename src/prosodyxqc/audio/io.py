"""Unified 16 kHz mono float32 audio loading and saving utilities."""

from __future__ import annotations

import math
import subprocess
import tempfile
from pathlib import Path
from typing import Union

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

TARGET_SAMPLE_RATE = 16_000


def resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int = TARGET_SAMPLE_RATE) -> np.ndarray:
    """High-quality polyphase resampling to target_sr."""
    if orig_sr == target_sr or len(audio) == 0:
        return audio.astype(np.float32, copy=False)
    gcd = math.gcd(orig_sr, target_sr)
    up = target_sr // gcd
    down = orig_sr // gcd
    resampled = resample_poly(audio.astype(np.float64), up, down)
    return resampled.astype(np.float32)


def load_audio(
    path: Union[str, Path],
    target_sr: int = TARGET_SAMPLE_RATE,
    mono: bool = True,
) -> tuple[np.ndarray, int]:
    """Load any audio file (WAV, FLAC, OGG, MP3, M4A) as float32 numpy array.

    Uses soundfile first; falls back to ffmpeg for MP3/M4A/WebM formats.
    NOTE: Does NOT peak-normalize audio, preserving true loudness/RMS cues.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Audio file not found: {file_path}")

    try:
        data, sr = sf.read(str(file_path), dtype="float32", always_2d=False)
    except Exception:
        # Fallback to ffmpeg decoding into temporary 16-bit PCM WAV
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
            cmd = [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(file_path),
                "-ac",
                "1" if mono else "2",
                "-ar",
                str(target_sr),
                "-f",
                "wav",
                tmp.name,
            ]
            subprocess.run(cmd, check=True)
            data, sr = sf.read(tmp.name, dtype="float32", always_2d=False)

    if mono and data.ndim > 1:
        data = np.mean(data, axis=-1, dtype=np.float32)

    if sr != target_sr:
        data = resample_audio(data, sr, target_sr)
        sr = target_sr

    return np.asarray(data, dtype=np.float32), sr


def save_audio(
    path: Union[str, Path],
    audio: np.ndarray,
    sr: int = TARGET_SAMPLE_RATE,
    subtype: str = "PCM_16",
) -> Path:
    """Write float32 waveform to WAV without rescaling loudness."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(np.asarray(audio, dtype=np.float32), -0.999, 0.999)
    sf.write(str(out_path), clipped, sr, subtype=subtype)
    return out_path


def audio_duration_sec(audio: np.ndarray, sr: int = TARGET_SAMPLE_RATE) -> float:
    return float(len(audio)) / float(sr) if sr > 0 else 0.0
