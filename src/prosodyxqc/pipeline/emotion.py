"""Speech Emotion Recognition (SER) backends: emotion2vec+ (FunASR) + acoustic fallback.

Maps upstream SER taxonomies (emotion2vec 9-class, Expresso styles, RAVDESS codes)
into the canonical ProsodyXQC v1.0 emotion vocabulary:
  excited | frustrated | angry | sad | urgent | None (neutral)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional, Protocol

import numpy as np

from prosodyxqc.audio.features import AcousticFeatures, SpeakerBaseline, extract_acoustic_features
from prosodyxqc.schema.tags import EMOTION_TAGS


@dataclass
class EmotionPrediction:
    emotion: Optional[str]  # One of EMOTION_TAGS or None (neutral)
    confidence: float
    raw_label: str
    scores: dict[str, float]

    def to_dict(self) -> dict:
        return asdict(self)


class EmotionClassifier(Protocol):
    def predict(
        self,
        audio: np.ndarray,
        sr: int,
        text: Optional[str] = None,
        features: Optional[AcousticFeatures] = None,
        baseline: Optional[SpeakerBaseline] = None,
    ) -> EmotionPrediction:
        ...


# Mapping from upstream dataset/SER labels to ProsodyXQC canonical (intensity_hint, emotion_hint)
UPSTREAM_LABEL_MAP: dict[str, tuple[Optional[str], Optional[str]]] = {
    # Expresso styles
    "default": (None, None),
    "neutral": (None, None),
    "calm": ("calm", None),
    "whisper": ("whisper", None),
    "happy": (None, "excited"),
    "laughing": (None, "excited"),
    "excited": (None, "excited"),
    "sad": (None, "sad"),
    "angry": (None, "angry"),
    "confused": (None, "frustrated"),
    "frustrated": (None, "frustrated"),
    "disgusted": (None, "frustrated"),
    "disgust": (None, "frustrated"),
    "fearful": (None, "urgent"),
    "fear": (None, "urgent"),
    "urgent": (None, "urgent"),
    "surprised": (None, "excited"),
    "surprise": (None, "excited"),
    "enunciated": (None, None),  # Expressive articulation -> word emphasis checked acoustically
    "essentials": (None, None),
    "shout": ("shout", None),
    "loud": ("loud", None),
}


def map_upstream_label(label: str) -> tuple[Optional[str], Optional[str]]:
    """Map an upstream dataset style/emotion string to (intensity, emotion)."""
    norm = label.strip().lower().replace("-", "_").split("/")[-1]
    return UPSTREAM_LABEL_MAP.get(norm, (None, None))


class AcousticProsodyEmotionClassifier:
    """Offline acoustic + lexical-cue emotion classifier fallback.

    Used when emotion2vec+ is not installed locally (e.g., CPU-only dev machines)
    and as an acoustic cross-check alongside neural SER predictions.
    """

    def __init__(self, confidence_threshold: float = 0.52) -> None:
        self.confidence_threshold = confidence_threshold

    def predict(
        self,
        audio: np.ndarray,
        sr: int,
        text: Optional[str] = None,
        features: Optional[AcousticFeatures] = None,
        baseline: Optional[SpeakerBaseline] = None,
    ) -> EmotionPrediction:
        f = features or extract_acoustic_features(audio, sr=sr, text=text, baseline=baseline)

        scores: dict[str, float] = {e: 0.05 for e in EMOTION_TAGS}
        scores["neutral"] = 0.45

        # Angry: high loudness + strong high-freq effort tilt + pitch elevation
        if f.rel_rms_db >= 4.5 and f.rel_effort_tilt_db >= 2.0:
            scores["angry"] += 0.45 + min(0.35, (f.rel_rms_db - 4.5) * 0.05)
        if f.rel_rms_db >= 2.0 and f.rel_effort_tilt_db >= 1.2:
            scores["frustrated"] += 0.35

        # Excited: wide pitch range + elevated F0 + brisk tempo
        if f.f0_range_semitones >= 6.5 and f.rel_f0_semitones >= 1.5:
            scores["excited"] += 0.48
        if f.rel_wpm_ratio >= 1.12 and f.rel_rms_db >= 1.5:
            scores["excited"] += 0.18

        # Urgent: very fast speaking rate + elevated energy/presence
        if f.rel_wpm_ratio >= 1.20:
            scores["urgent"] += 0.50 + min(0.30, (f.rel_wpm_ratio - 1.20) * 1.2)
        if f.rel_rms_db >= 2.0 and f.rel_wpm_ratio >= 1.12:
            scores["urgent"] += 0.20

        # Sad: lower RMS, narrower pitch or lower F0, slower tempo
        if f.rel_rms_db <= -2.5 and f.rel_wpm_ratio <= 0.90 and f.spectral_flatness < 0.18:
            scores["sad"] += 0.52
        if f.rel_f0_semitones <= -1.8 and f.rel_rms_db <= -2.0:
            scores["sad"] += 0.25

        # Normalize into probability distribution
        total = sum(scores.values())
        probs = {k: round(v / total, 4) for k, v in scores.items()}
        best_label = max(probs, key=probs.get)  # type: ignore[arg-type]
        best_conf = probs[best_label]

        if best_label == "neutral" or best_conf < self.confidence_threshold:
            return EmotionPrediction(
                emotion=None,
                confidence=probs["neutral"],
                raw_label="neutral",
                scores=probs,
            )

        return EmotionPrediction(
            emotion=best_label,
            confidence=best_conf,
            raw_label=best_label,
            scores=probs,
        )


class Emotion2VecClassifier:
    """Production Speech Emotion Recognition backed by `emotion2vec/emotion2vec_plus_large` via FunASR."""

    _E2V_TO_SCHEMA: dict[str, Optional[str]] = {
        "angry": "angry",
        "disgusted": "frustrated",
        "fearful": "urgent",
        "happy": "excited",
        "neutral": None,
        "other": None,
        "sad": "sad",
        "surprised": "excited",
        "<unk>": None,
    }

    def __init__(
        self,
        model_id: str = "iic/emotion2vec_plus_large",
        confidence_threshold: float = 0.55,
    ) -> None:
        from funasr import AutoModel  # type: ignore

        self.model = AutoModel(model=model_id, hub="hf")
        self.confidence_threshold = confidence_threshold

    def predict(
        self,
        audio: np.ndarray,
        sr: int,
        text: Optional[str] = None,
        features: Optional[AcousticFeatures] = None,
        baseline: Optional[SpeakerBaseline] = None,
    ) -> EmotionPrediction:
        import tempfile
        from prosodyxqc.audio.io import save_audio

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
            save_audio(tmp.name, audio, sr=sr)
            res = self.model.generate(tmp.name, granularity="utterance", extract_embedding=False)

        if not res or not isinstance(res, list):
            return EmotionPrediction(emotion=None, confidence=0.0, raw_label="unknown", scores={})

        item = res[0]
        labels = item.get("labels", [])
        raw_scores = item.get("scores", [])
        score_map: dict[str, float] = {}
        for lbl, sc in zip(labels, raw_scores):
            clean_lbl = str(lbl).split("/")[-1].strip().lower()
            score_map[clean_lbl] = round(float(sc), 4)

        if not score_map:
            return EmotionPrediction(emotion=None, confidence=0.0, raw_label="unknown", scores={})

        best_raw = max(score_map, key=score_map.get)  # type: ignore[arg-type]
        best_score = score_map[best_raw]
        mapped = self._E2V_TO_SCHEMA.get(best_raw)

        # Refine angry vs frustrated using acoustic effort & loudness
        if mapped == "angry" and features is not None and features.rel_rms_db < 4.5:
            mapped = "frustrated"

        if mapped is None or best_score < self.confidence_threshold:
            return EmotionPrediction(
                emotion=None,
                confidence=best_score,
                raw_label=best_raw,
                scores=score_map,
            )

        return EmotionPrediction(
            emotion=mapped,
            confidence=best_score,
            raw_label=best_raw,
            scores=score_map,
        )


def create_emotion_classifier(
    backend: str = "auto",
    model_id: str = "iic/emotion2vec_plus_large",
    confidence_threshold: float = 0.55,
) -> EmotionClassifier:
    """Instantiate emotion2vec+ if requested/available, else acoustic fallback."""
    if backend == "emotion2vec":
        return Emotion2VecClassifier(model_id=model_id, confidence_threshold=confidence_threshold)
    if backend == "acoustic":
        return AcousticProsodyEmotionClassifier(confidence_threshold=confidence_threshold)

    try:
        return Emotion2VecClassifier(model_id=model_id, confidence_threshold=confidence_threshold)
    except Exception:
        return AcousticProsodyEmotionClassifier(confidence_threshold=confidence_threshold)
