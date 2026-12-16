"""Audio I/O, acoustic prosody feature extraction, and DSP augmentation."""

from prosodyxqc.audio.augment import apply_prosody_dsp, apply_word_emphasis_dsp
from prosodyxqc.audio.features import (
    AcousticFeatures,
    SpeakerBaseline,
    WordAcousticFeatures,
    compute_speaker_baseline,
    extract_acoustic_features,
    extract_word_prominence,
)
from prosodyxqc.audio.io import TARGET_SAMPLE_RATE, load_audio, save_audio

__all__ = [
    "TARGET_SAMPLE_RATE",
    "load_audio",
    "save_audio",
    "AcousticFeatures",
    "SpeakerBaseline",
    "WordAcousticFeatures",
    "compute_speaker_baseline",
    "extract_acoustic_features",
    "extract_word_prominence",
    "apply_prosody_dsp",
    "apply_word_emphasis_dsp",
]
