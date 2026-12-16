"""Acoustic prosody DSP transforms & realistic microphone augmentation.

Used both for:
1. Synthesizing realistic acoustic prosody variations (whisper breathiness,
   shout vocal-effort spectral tilt + loudness, calm warmth, word-level stress)
   on top of neural TTS waveforms.
2. Data augmentation during LoRA training (room noise, mic gain jitter) so the
   model generalizes across microphones without overfitting to studio gain.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.signal import butter, filtfilt, sosfiltfilt


def _db_to_linear(db: float) -> float:
    return float(10.0 ** (db / 20.0))


def _set_active_rms_dbfs(audio: np.ndarray, target_dbfs: float) -> np.ndarray:
    x = np.asarray(audio, dtype=np.float32)
    energy = np.abs(x)
    if len(x) == 0 or np.max(energy) < 1e-7:
        return x
    active = x[energy > (np.percentile(energy, 90) * 0.1)]
    if len(active) < 16:
        active = x
    cur_rms = float(np.sqrt(np.mean(active**2) + 1e-12))
    target_rms = _db_to_linear(target_dbfs)
    gain = target_rms / max(cur_rms, 1e-8)
    y = x * gain
    # Soft-clip limiter only above 0.92 to avoid harsh digital clipping
    peak = float(np.max(np.abs(y)))
    if peak > 0.95:
        y = np.tanh(y * 1.15) * 0.92
    return y.astype(np.float32)


def _band_filter(audio: np.ndarray, sr: int, low_hz: Optional[float], high_hz: Optional[float], order: int = 3) -> np.ndarray:
    nyq = 0.5 * sr
    if low_hz and high_hz:
        sos = butter(order, [max(10.0, low_hz) / nyq, min(nyq - 50.0, high_hz) / nyq], btype="bandpass", output="sos")
    elif low_hz:
        sos = butter(order, max(10.0, low_hz) / nyq, btype="highpass", output="sos")
    elif high_hz:
        sos = butter(order, min(nyq - 50.0, high_hz) / nyq, btype="lowpass", output="sos")
    else:
        return audio
    return sosfiltfilt(sos, audio.astype(np.float64)).astype(np.float32)


def _extract_amplitude_envelope(audio: np.ndarray, sr: int, cutoff_hz: float = 35.0) -> np.ndarray:
    rect = np.abs(audio.astype(np.float64))
    b, a = butter(2, cutoff_hz / (0.5 * sr), btype="lowpass")
    env = filtfilt(b, a, rect)
    return np.maximum(0.0, env).astype(np.float32)


def apply_prosody_dsp(
    audio: np.ndarray,
    sr: int = 16_000,
    intensity: Optional[str] = None,
    emotion: Optional[str] = None,
    base_dbfs: float = -22.0,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Apply acoustically grounded prosody transformations to a clean speech waveform.

    Preserves speech intelligibility while injecting physically realistic spectral
    and loudness cues corresponding to each ProsodyXQC tag.
    """
    gen = rng if rng is not None else np.random.default_rng(42)
    y = np.asarray(audio, dtype=np.float32).copy()
    if len(y) < 64:
        return y

    target_dbfs = base_dbfs

    if intensity == "whisper":
        # Whisper: high-pass remove strong fundamental voicing, blend envelope-modulated
        # bandpass aspiration noise to mimic turbulent breathy glottal airflow, attenuate loudness.
        hp = _band_filter(y, sr, low_hz=450.0, high_hz=6200.0, order=3)
        env = _extract_amplitude_envelope(y, sr, cutoff_hz=30.0)
        noise = gen.standard_normal(len(y)).astype(np.float32)
        breath = _band_filter(noise, sr, low_hz=700.0, high_hz=4800.0, order=2)
        breath = breath / (np.std(breath) + 1e-6) * env * 0.95
        y = 0.52 * hp + 0.48 * breath
        target_dbfs = base_dbfs - float(gen.uniform(11.0, 14.5))

    elif intensity == "calm":
        # Calm: gentle high-frequency warmth, slight dynamic compression, slightly below neutral
        warm = _band_filter(y, sr, low_hz=None, high_hz=4800.0, order=2)
        y = 0.75 * y + 0.25 * warm
        target_dbfs = base_dbfs - float(gen.uniform(2.0, 4.0))

    elif intensity == "loud":
        # Loud: +5.5 to +8.5 dB + mild 1.2-4 kHz vocal effort shelf
        effort = _band_filter(y, sr, low_hz=1200.0, high_hz=4200.0, order=2)
        y = y + 0.45 * effort
        target_dbfs = base_dbfs + float(gen.uniform(5.8, 8.5))

    elif intensity == "shout":
        # Shout: +10.5 to +13.5 dB + strong 1.2-4.5 kHz glottal effort boost + subtle vocal grit
        effort = _band_filter(y, sr, low_hz=1100.0, high_hz=4500.0, order=2)
        y = y + 0.85 * effort
        y = np.tanh(y * 1.45) / 1.15
        target_dbfs = base_dbfs + float(gen.uniform(10.5, 13.0))

    # Secondary emotion-specific spectral/loudness coloration when no stronger intensity overrides
    if emotion == "sad" and intensity is None:
        warm = _band_filter(y, sr, low_hz=None, high_hz=3800.0, order=2)
        y = 0.6 * y + 0.4 * warm
        target_dbfs = base_dbfs - float(gen.uniform(3.0, 5.5))
    elif emotion == "excited" and intensity is None:
        bright = _band_filter(y, sr, low_hz=1500.0, high_hz=5500.0, order=2)
        y = y + 0.25 * bright
        target_dbfs = base_dbfs + float(gen.uniform(1.5, 3.5))
    elif emotion in {"angry", "frustrated"} and intensity is None:
        effort = _band_filter(y, sr, low_hz=1100.0, high_hz=4000.0, order=2)
        y = y + 0.35 * effort
        target_dbfs = base_dbfs + float(gen.uniform(2.0, 4.2))
    elif emotion == "urgent" and intensity is None:
        presence = _band_filter(y, sr, low_hz=1400.0, high_hz=4500.0, order=2)
        y = y + 0.30 * presence
        target_dbfs = base_dbfs + float(gen.uniform(2.0, 4.0))

    y = _set_active_rms_dbfs(y, target_dbfs)

    # Subtle realistic microphone noise floor (-56 to -48 dBFS) so absolute SNR stays realistic
    noise_floor_rms = _db_to_linear(float(gen.uniform(-56.0, -50.0)))
    mic_noise = gen.standard_normal(len(y)).astype(np.float32) * noise_floor_rms
    y = np.clip(y + mic_noise, -0.99, 0.99).astype(np.float32)
    return y


def apply_word_emphasis_dsp(
    audio: np.ndarray,
    sr: int,
    start_sec: float,
    end_sec: float,
    boost_db: float = 5.5,
) -> np.ndarray:
    """Boost local energy and presence on a specific word span to synthesize <emphasis>."""
    y = np.asarray(audio, dtype=np.float32).copy()
    n = len(y)
    s = max(0, min(n - 1, int(start_sec * sr)))
    e = max(s + 1, min(n, int(end_sec * sr)))
    seg_len = e - s
    if seg_len < 32:
        return y

    # Smooth raised-cosine fade at edges (15ms) to avoid clicks
    fade = min(int(0.015 * sr), seg_len // 4)
    gain_env = np.ones(seg_len, dtype=np.float32) * _db_to_linear(boost_db)
    if fade > 1:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade, dtype=np.float32)))
        gain_env[:fade] = 1.0 + (gain_env[:fade] - 1.0) * ramp
        gain_env[-fade:] = 1.0 + (gain_env[-fade:] - 1.0) * ramp[::-1]

    seg = y[s:e] * gain_env
    if seg_len > 64:
        presence = _band_filter(seg, sr, low_hz=1200.0, high_hz=4000.0, order=2)
        seg = seg + 0.25 * presence
    y[s:e] = np.clip(seg, -0.98, 0.98)
    return y
