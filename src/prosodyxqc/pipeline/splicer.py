"""Prosody Tag Splicer: fuses alignment + acoustics + SER -> canonical tagged transcript."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Literal, Optional, Sequence

import numpy as np

from prosodyxqc.audio.features import (
    AcousticFeatures,
    SpeakerBaseline,
    WordAcousticFeatures,
    extract_acoustic_features,
    extract_word_prominence,
)
from prosodyxqc.pipeline.aligner import EnergyVADAligner, WordAligner, WordTimestamp
from prosodyxqc.pipeline.emotion import (
    AcousticProsodyEmotionClassifier,
    EmotionClassifier,
    EmotionPrediction,
    map_upstream_label,
)
from prosodyxqc.schema.tags import (
    canonicalize_tagged_text,
    render_segment_tags,
    validate_tagged_text,
)


@dataclass
class SplicerConfig:
    whisper_rel_rms_db: float = -9.5
    whisper_min_flatness: float = 0.14
    calm_rel_rms_db: float = -2.0
    loud_rel_rms_db: float = 5.0
    shout_rel_rms_db: float = 9.8
    shout_min_effort_tilt_delta_db: float = 2.0
    prominence_threshold: float = 1.65
    max_emphasized_ratio: float = 0.25
    emit_calm_standalone: bool = False  # Emit [calm] primarily in contrastive windows or explicit priors
    close_order: Literal["lifo", "fifo"] = "lifo"


@dataclass
class SplicedRecord:
    """Output of the automated pseudo-labeling pipeline for a single utterance."""

    id: str
    audio_path: str
    plain_text: str
    tagged_text: str
    speaker_id: str
    source: str
    duration_sec: float
    intensity: Optional[str]
    emotion: Optional[str]
    emphasized_words: list[str]
    acoustic_features: dict
    emotion_prediction: dict
    word_timestamps: list[dict] = field(default_factory=list)
    schema_valid: bool = True

    def to_dict(self) -> dict:
        return asdict(self)


def classify_intensity(
    features: AcousticFeatures,
    cfg: SplicerConfig,
    prior_intensity: Optional[str] = None,
) -> Optional[str]:
    """Classify segment loudness/intensity from relative acoustics + optional gold prior."""
    if prior_intensity in {"whisper", "calm", "loud", "shout"}:
        # Cross-verify whisper/shout priors so acoustic signal aligns
        return prior_intensity

    # Whisper: very low relative RMS OR strongly breathy/unvoiced high spectral flatness
    if features.rel_rms_db <= cfg.whisper_rel_rms_db or (
        features.rel_rms_db <= -6.5
        and features.spectral_flatness >= cfg.whisper_min_flatness
        and features.voicing_ratio < 0.45
    ):
        return "whisper"

    # Shout: extreme relative loudness + elevated high-frequency vocal effort
    if features.rel_rms_db >= cfg.shout_rel_rms_db and _check_shout_effort(features, cfg):
        return "shout"

    # Loud: clearly elevated loudness
    if features.rel_rms_db >= cfg.loud_rel_rms_db:
        return "loud"

    # Calm: optionally emitted standalone if low energy & very steady pitch
    if (
        cfg.emit_calm_standalone
        and features.rel_rms_db <= cfg.calm_rel_rms_db
        and features.dynamic_range_db <= 12.0
        and features.f0_range_semitones <= 5.0
    ):
        return "calm"

    return None


# Small helper bound cleanly without mutating AcousticFeatures API
def _check_shout_effort(features: AcousticFeatures, cfg: SplicerConfig) -> bool:
    return (
        features.rel_effort_tilt_db >= cfg.shout_min_effort_tilt_delta_db
        or features.rel_rms_db >= (cfg.shout_rel_rms_db + 2.0)
    )


def splice_word_emphasis(
    words: Sequence[str],
    emphasized_indices: set[int],
) -> str:
    """Inject <emphasis>...</emphasis> around contiguous emphasized word indices (max 3 words)."""
    if not words:
        return ""
    out: list[str] = []
    i = 0
    n = len(words)
    while i < n:
        if i in emphasized_indices:
            j = i
            while j + 1 < n and (j + 1) in emphasized_indices and (j + 1 - i) < 3:
                j += 1
            phrase = " ".join(words[i : j + 1])
            out.append(f"<emphasis>{phrase}</emphasis>")
            i = j + 1
        else:
            out.append(words[i])
            i += 1
    return " ".join(out)


class ProsodySplicer:
    """End-to-end automated pseudo-labeling splicer."""

    def __init__(
        self,
        aligner: Optional[WordAligner] = None,
        emotion_classifier: Optional[EmotionClassifier] = None,
        config: Optional[SplicerConfig] = None,
    ) -> None:
        self.aligner = aligner or EnergyVADAligner()
        self.emotion_classifier = emotion_classifier or AcousticProsodyEmotionClassifier()
        self.config = config or SplicerConfig()

    def label_utterance(
        self,
        sample_id: str,
        audio: np.ndarray,
        sr: int,
        plain_text: str,
        audio_path: str,
        speaker_id: str = "spk_unknown",
        source: str = "unknown",
        baseline: Optional[SpeakerBaseline] = None,
        upstream_style: Optional[str] = None,
        is_neutral_control: bool = False,
        explicit_emphasis_indices: Optional[set[int]] = None,
        known_word_timestamps: Optional[list[WordTimestamp]] = None,
    ) -> SplicedRecord:
        """Analyze audio, align words, classify prosody/emotion, and splice canonical tags."""
        clean_text = " ".join(plain_text.strip().split())
        features = extract_acoustic_features(audio, sr=sr, text=clean_text, baseline=baseline)

        word_ts = (
            known_word_timestamps
            if known_word_timestamps is not None
            else self.aligner.align(audio, sr, clean_text, audio_path=audio_path)
        )

        # Neutral control utterances (e.g. LibriSpeech clean) stay strictly untagged
        # so the fine-tuned LoRA learns NOT to hallucinate tags on neutral speech.
        if is_neutral_control:
            emo_pred = EmotionPrediction(
                emotion=None, confidence=1.0, raw_label="neutral_control", scores={"neutral": 1.0}
            )
            return SplicedRecord(
                id=sample_id,
                audio_path=audio_path,
                plain_text=clean_text,
                tagged_text=clean_text,
                speaker_id=speaker_id,
                source=source,
                duration_sec=features.duration_sec,
                intensity=None,
                emotion=None,
                emphasized_words=[],
                acoustic_features=features.to_dict(),
                emotion_prediction=emo_pred.to_dict(),
                word_timestamps=[w.to_dict() for w in word_ts],
                schema_valid=True,
            )

        prior_intensity, prior_emotion = (
            map_upstream_label(upstream_style) if upstream_style else (None, None)
        )

        # Intensity decision
        if prior_intensity in {"whisper", "calm", "loud", "shout"}:
            intensity: Optional[str] = prior_intensity
        elif features.rel_rms_db <= self.config.whisper_rel_rms_db or (
            features.rel_rms_db <= -6.5
            and features.spectral_flatness >= self.config.whisper_min_flatness
            and features.voicing_ratio < 0.45
        ):
            intensity = "whisper"
        elif features.rel_rms_db >= self.config.shout_rel_rms_db and _check_shout_effort(
            features, self.config
        ):
            intensity = "shout"
        elif features.rel_rms_db >= self.config.loud_rel_rms_db:
            intensity = "loud"
        elif (
            self.config.emit_calm_standalone
            and features.rel_rms_db <= self.config.calm_rel_rms_db
            and features.dynamic_range_db <= 12.0
        ):
            intensity = "calm"
        else:
            intensity = None

        # Emotion decision (gold dataset prior takes precedence when present, verified by SER)
        emo_pred = self.emotion_classifier.predict(
            audio, sr=sr, text=clean_text, features=features, baseline=baseline
        )
        emotion = prior_emotion if prior_emotion is not None else emo_pred.emotion

        # Word-level emphasis detection
        words = clean_text.split()
        emph_indices: set[int] = set()
        if explicit_emphasis_indices is not None:
            emph_indices = {i for i in explicit_emphasis_indices if 0 <= i < len(words)}
        elif word_ts and len(word_ts) == len(words):
            prom = extract_word_prominence(
                audio,
                sr=sr,
                word_timestamps=[w.to_tuple() for w in word_ts],
                prominence_threshold=self.config.prominence_threshold,
                max_emphasized_ratio=self.config.max_emphasized_ratio,
            )
            emph_indices = {idx for idx, wp in enumerate(prom) if wp.is_emphasized}

        inner_text = splice_word_emphasis(words, emph_indices) if emph_indices else clean_text
        tagged = render_segment_tags(
            inner_text,
            intensity=intensity,
            emotion=emotion,
            close_order=self.config.close_order,
        )
        tagged = canonicalize_tagged_text(tagged, close_order=self.config.close_order)
        val = validate_tagged_text(tagged, strict_lifo=(self.config.close_order == "lifo"))

        return SplicedRecord(
            id=sample_id,
            audio_path=audio_path,
            plain_text=clean_text,
            tagged_text=tagged,
            speaker_id=speaker_id,
            source=source,
            duration_sec=features.duration_sec,
            intensity=intensity,
            emotion=emotion,
            emphasized_words=[words[i] for i in sorted(emph_indices)],
            acoustic_features=features.to_dict(),
            emotion_prediction=emo_pred.to_dict(),
            word_timestamps=[w.to_dict() for w in word_ts],
            schema_valid=val.is_valid,
        )
