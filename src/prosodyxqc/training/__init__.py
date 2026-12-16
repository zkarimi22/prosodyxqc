"""LoRA fine-tuning stack for Prosody-Aware Whisper and Qwen2-Audio."""

from prosodyxqc.training.feature_extractor import (
    compute_log_mel_numpy,
    extract_energy_preserving_log_mel,
)

__all__ = [
    "compute_log_mel_numpy",
    "extract_energy_preserving_log_mel",
]
