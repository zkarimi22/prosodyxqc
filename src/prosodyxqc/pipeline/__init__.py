"""Automated prosody pseudo-labeling, alignment, splicing, packing, and data synthesis."""

from prosodyxqc.pipeline.aligner import WordAligner, WordTimestamp, create_aligner
from prosodyxqc.pipeline.emotion import EmotionClassifier, EmotionPrediction, create_emotion_classifier
from prosodyxqc.pipeline.packer import pack_utterances
from prosodyxqc.pipeline.splicer import ProsodySplicer, SplicerConfig, SplicedRecord

__all__ = [
    "WordAligner",
    "WordTimestamp",
    "create_aligner",
    "EmotionClassifier",
    "EmotionPrediction",
    "create_emotion_classifier",
    "ProsodySplicer",
    "SplicerConfig",
    "SplicedRecord",
    "pack_utterances",
]
