"""Audio feature extraction utilities for Prosody-Aware Whisper fine-tuning.

Includes:
1. Pure-NumPy reference implementation of standard Whisper log-mel clamping vs
   fixed-ceiling energy-preserving log-mel clamping (for testing and verification).
2. `build_whisper_feature_extractor()` factory returning either standard
   `WhisperFeatureExtractor` (100% CTranslate2/Faster-Whisper compatible) or
   `ProsodyWhisperFeatureExtractor` (fixed-dBFS ceiling for PyTorch deployments).
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np


def compute_log_mel_numpy(
    power_mel_spec: np.ndarray,
    preserve_gain_floor: bool = False,
    reference_log_max: float = 0.0,
    dynamic_range_log10: float = 8.0,
) -> np.ndarray:
    """Apply either standard Whisper per-clip log-mel clamping or fixed-ceiling clamping.

    Standard Whisper:
        log_spec = log10(clip(mel, 1e-10))
        log_spec = max(log_spec, log_spec.max() - 8.0)   <-- shifts quiet & loud clips to same peak!
        log_spec = (log_spec + 4.0) / 4.0

    Fixed-ceiling Energy-Preserving mode (`preserve_gain_floor=True`):
        log_spec = log10(clip(mel, 1e-10))
        log_spec = clip(log_spec, reference_log_max - 8.0, reference_log_max)
        log_spec = (log_spec - (reference_log_max - 4.0)) / 4.0
        --> Preserves absolute loudness differences between quiet [whisper] and [shout] clips!
    """
    log_spec = np.log10(np.clip(power_mel_spec, a_min=1e-10, a_max=None))
    if preserve_gain_floor:
        floor = reference_log_max - dynamic_range_log10
        log_spec = np.clip(log_spec, a_min=floor, a_max=reference_log_max)
        norm = (log_spec - (reference_log_max - dynamic_range_log10 / 2.0)) / (dynamic_range_log10 / 2.0)
    else:
        log_spec = np.maximum(log_spec, np.max(log_spec) - dynamic_range_log10)
        norm = (log_spec + dynamic_range_log10 / 2.0) / (dynamic_range_log10 / 2.0)
    return norm.astype(np.float32)


def extract_energy_preserving_log_mel(
    audio: np.ndarray,
    sr: int = 16_000,
    n_fft: int = 400,
    hop_length: int = 160,
    n_mels: int = 128,
    preserve_gain_floor: bool = True,
    reference_log_max: float = 2.0,
) -> np.ndarray:
    """Lightweight STFT->mel helper (NumPy/SciPy) demonstrating energy preservation."""
    from scipy.signal import stft

    _, _, Zxx = stft(audio.astype(np.float32), fs=sr, nperseg=n_fft, noverlap=n_fft - hop_length)
    mag_sq = (np.abs(Zxx) ** 2) * (n_fft**2)
    # Simple triangular mel filterbank approximation for verification
    n_freqs = mag_sq.shape[0]
    freqs = np.linspace(0, sr / 2.0, n_freqs)
    mel_min = 2595.0 * np.log10(1.0 + 0.0 / 700.0)
    mel_max = 2595.0 * np.log10(1.0 + (sr / 2.0) / 700.0)
    mel_pts = np.linspace(mel_min, mel_max, n_mels + 2)
    hz_pts = 700.0 * (10.0 ** (mel_pts / 2595.0) - 1.0)
    fb = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for m in range(n_mels):
        left, center, right = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        up = (freqs - left) / max(center - left, 1e-6)
        down = (right - freqs) / max(right - center, 1e-6)
        fb[m] = np.maximum(0.0, np.minimum(up, down))
    mel_power = fb @ mag_sq
    return compute_log_mel_numpy(
        mel_power,
        preserve_gain_floor=preserve_gain_floor,
        reference_log_max=reference_log_max,
    )


def build_whisper_feature_extractor(
    base_model_id: str = "openai/whisper-large-v3-turbo",
    preserve_gain_floor: bool = False,
    reference_log_max: float = 0.0,
) -> Any:
    """Instantiate Hugging Face WhisperFeatureExtractor (standard or fixed-ceiling).

    Requires `transformers` (installed via `requirements-train.txt`).
    """
    from transformers import WhisperFeatureExtractor  # type: ignore

    if not preserve_gain_floor:
        return WhisperFeatureExtractor.from_pretrained(base_model_id)

    base = WhisperFeatureExtractor.from_pretrained(base_model_id)

    class ProsodyWhisperFeatureExtractor(WhisperFeatureExtractor):
        """WhisperFeatureExtractor subclass that replaces per-clip max clamping with a fixed ceiling."""

        def __init__(self, *args: Any, ref_log_max: float = 0.0, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.ref_log_max = ref_log_max

        def _np_extract_fbank_features(self, waveform_batch: np.ndarray, device: Optional[str] = None) -> np.ndarray:
            # Extract standard features, then recompute without per-clip max shift using torch/numpy STFT
            import torch  # type: ignore

            wave_t = torch.tensor(waveform_batch, dtype=torch.float32)
            window = torch.hann_window(self.n_fft)
            stft = torch.stft(wave_t, self.n_fft, self.hop_length, window=window, return_complex=True)
            magnitudes = stft[..., :-1].abs() ** 2
            mel_filters = torch.tensor(self.mel_filters, dtype=torch.float32)
            mel_spec = mel_filters.T @ magnitudes
            log_spec = torch.clamp(mel_spec, min=1e-10).log10()
            floor = self.ref_log_max - 8.0
            log_spec = torch.clamp(log_spec, min=floor, max=self.ref_log_max)
            log_spec = (log_spec - (self.ref_log_max - 4.0)) / 4.0
            return log_spec.numpy()

    return ProsodyWhisperFeatureExtractor(
        feature_size=base.feature_size,
        sampling_rate=base.sampling_rate,
        hop_length=base.hop_length,
        chunk_length=base.chunk_length,
        n_fft=base.n_fft,
        padding_value=base.padding_value,
        return_attention_mask=base.return_attention_mask,
        ref_log_max=reference_log_max,
    )
