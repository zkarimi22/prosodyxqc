"""Prosody inline tag schema, parser, validator, and dataset auditor."""

from prosodyxqc.schema.tags import (
    ALL_SPECIAL_TOKENS,
    CLOSING_TOKENS,
    EMOTION_TAGS,
    EMPHASIS_TAG,
    INTENSITY_TAGS,
    OPENING_TOKENS,
    TAG_SEMANTIC_SEEDS,
    ParsedTranscript,
    TagSpan,
    ValidationResult,
    canonicalize_tagged_text,
    extract_tag_counts,
    parse_tagged_text,
    render_segment_tags,
    strip_tags,
    validate_tagged_text,
)
from prosodyxqc.schema.validator import DatasetAuditReport, audit_dataset_records

__all__ = [
    "ALL_SPECIAL_TOKENS",
    "CLOSING_TOKENS",
    "EMOTION_TAGS",
    "EMPHASIS_TAG",
    "INTENSITY_TAGS",
    "OPENING_TOKENS",
    "TAG_SEMANTIC_SEEDS",
    "ParsedTranscript",
    "TagSpan",
    "ValidationResult",
    "canonicalize_tagged_text",
    "extract_tag_counts",
    "parse_tagged_text",
    "render_segment_tags",
    "strip_tags",
    "validate_tagged_text",
    "DatasetAuditReport",
    "audit_dataset_records",
]
