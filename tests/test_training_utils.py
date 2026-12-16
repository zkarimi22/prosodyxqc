"""Tests for training utilities: energy-preserving mel normalization & YAML configs."""

from pathlib import Path

import numpy as np
import yaml

from prosodyxqc.training.feature_extractor import compute_log_mel_numpy, extract_energy_preserving_log_mel


def test_energy_preserving_mel_keeps_loudness_contrast():
    # Synthetic mel spectrogram where loud clip has 100x power (+20 dB) over quiet clip
    quiet_mel = np.full((128, 100), 1e-3, dtype=np.float32)
    loud_mel = np.full((128, 100), 1e-1, dtype=np.float32)

    # Standard Whisper per-clip max clamping: relative dynamic range shifts identically
    q_std = compute_log_mel_numpy(quiet_mel, preserve_gain_floor=False)
    l_std = compute_log_mel_numpy(loud_mel, preserve_gain_floor=False)
    # In fixed-ceiling mode, loud clip strictly exceeds quiet clip by 0.5 normalized units (2.0 log10 / 4.0)
    q_fix = compute_log_mel_numpy(quiet_mel, preserve_gain_floor=True, reference_log_max=0.0)
    l_fix = compute_log_mel_numpy(loud_mel, preserve_gain_floor=True, reference_log_max=0.0)

    assert np.allclose(l_fix - q_fix, 0.5, atol=1e-4)
    assert float(np.mean(l_fix)) > float(np.mean(q_fix))
    assert q_std.shape == (128, 100)
    assert l_std.shape == (128, 100)


def test_extract_energy_preserving_log_mel_shapes():
    wav = np.random.default_rng(0).standard_normal(16_000).astype(np.float32) * 0.05
    mel = extract_energy_preserving_log_mel(wav, sr=16_000, n_mels=128)
    assert mel.shape[0] == 128
    assert mel.dtype == np.float32


def test_all_yaml_configs_valid():
    root = Path(__file__).resolve().parents[1]
    for name in [
        "configs/whisper_turbo_lora.yaml",
        "configs/whisper_turbo_qlora_24gb.yaml",
        "configs/qwen2_audio_lora.yaml",
        "configs/labeling_pipeline.yaml",
    ]:
        data = yaml.safe_load((root / name).read_text(encoding="utf-8"))
        assert isinstance(data, dict)
        assert len(data) > 0
