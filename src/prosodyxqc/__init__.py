"""ProsodyXQC: Prosody-Aware Speech-to-Text (STT) for LLM Dictation."""

__version__ = "0.1.0"

from prosodyxqc.schema.tags import (
    ALL_SPECIAL_TOKENS,
    EMOTION_TAGS,
    EMPHASIS_TAG,
    INTENSITY_TAGS,
    canonicalize_tagged_text,
    parse_tagged_text,
    strip_tags,
    validate_tagged_text,
)

__all__ = [
    "__version__",
    "ALL_SPECIAL_TOKENS",
    "EMOTION_TAGS",
    "EMPHASIS_TAG",
    "INTENSITY_TAGS",
    "canonicalize_tagged_text",
    "parse_tagged_text",
    "strip_tags",
    "validate_tagged_text",
]
