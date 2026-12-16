"""Tests for acoustic DSP features (RMS, F0 YIN, flatness, effort tilt, word prominence, augmentation)."""

import numpy as np

from prosodyxqc.audio.augment import apply_prosody_dsp, apply_word_emphasis_dsp
from prosodyxqc.audio.features import (
    SpeakerBaseline,
    compute_speaker_baseline,
    extract_acoustic_features,
    extract_word_prominence,
)


def _make_voiced_signal(f0_hz: float = 180.0, duration: float = 1.5, sr: int = 16_000, amp: float = 0.1) -> np.ndarray:
    t = np.arange(int(duration * sr), dtype=np.float32) / sr
    # Realistic voiced speech harmonics spanning F0 through F1/F2/F3 formants (180 Hz - 2880 Hz)
    sig = np.zeros_like(t)
    for k in range(1, 17):
        sig += (1.0 / (k**0.9)) * np.sin(2 * np.pi * k * f0_hz * t)
    return (sig / np.max(np.abs(sig)) * amp).astype(np.float32)


def test_f0_and_loudness_extraction():
    sr = 16_000
    sig = _make_voiced_signal(f0_hz=180.0, duration=1.5, sr=sr, amp=0.12)
    feats = extract_acoustic_features(sig, sr=sr, text="one two three four")
    assert 170.0 <= feats.f0_median_hz <= 190.0
    assert feats.voicing_ratio > 0.7
    assert feats.spectral_flatness < 0.08
    assert feats.speaking_rate_wpm > 100.0


def test_whisper_vs_shout_acoustic_separation():
    sr = 16_000
    base_wav = _make_voiced_signal(f0_hz=170.0, duration=1.5, sr=sr, amp=0.12)
    rng = np.random.default_rng(7)
    neutral_wav = apply_prosody_dsp(base_wav, sr=sr, intensity=None, base_dbfs=-22.0, rng=rng)
    whisper_wav = apply_prosody_dsp(base_wav, sr=sr, intensity="whisper", base_dbfs=-22.0, rng=rng)
    shout_wav = apply_prosody_dsp(base_wav, sr=sr, intensity="shout", base_dbfs=-22.0, rng=rng)

    f_neut = extract_acoustic_features(neutral_wav, sr=sr, text="check the logs now")
    baseline = compute_speaker_baseline("spk1", [f_neut])
    f_whisp = extract_acoustic_features(whisper_wav, sr=sr, text="check the logs now", baseline=baseline)
    f_shout = extract_acoustic_features(shout_wav, sr=sr, text="check the logs now", baseline=baseline)

    # Loudness ordering: whisper << neutral << shout
    assert f_whisp.rel_rms_db < -9.0
    assert f_shout.rel_rms_db > 9.0
    # Breathiness & vocal effort tilt separation (survives peak normalization!)
    assert f_whisp.spectral_flatness > f_neut.spectral_flatness * 2.0
    assert f_shout.effort_tilt_db > f_neut.effort_tilt_db


def test_word_emphasis_detection():
    sr = 16_000
    wav = _make_voiced_signal(f0_hz=160.0, duration=2.0, sr=sr, amp=0.08)
    # Emphasize the 3rd word ("production") between 0.8s and 1.2s
    boosted = apply_word_emphasis_dsp(wav, sr=sr, start_sec=0.8, end_sec=1.2, boost_db=6.5)
    word_ts = [
        ("update", 0.0, 0.4),
        ("the", 0.4, 0.8),
        ("production", 0.8, 1.2),
        ("config", 1.2, 1.6),
        ("now", 1.6, 2.0),
    ]
    prom = extract_word_prominence(boosted, sr=sr, word_timestamps=word_ts, prominence_threshold=1.3)
    emphasized = [w.word for w in prom if w.is_emphasized]
    assert "production" in emphasized
