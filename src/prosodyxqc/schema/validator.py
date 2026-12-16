"""Dataset-level schema auditing and quality checks."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any, Iterable

from prosodyxqc.schema.tags import ALL_TAG_NAMES, parse_tagged_text, strip_tags


@dataclass
class DatasetAuditReport:
    total_samples: int
    valid_samples: int
    invalid_samples: int
    neutral_untagged_samples: int
    neutral_ratio: float
    total_duration_sec: float
    tag_counts: dict[str, int]
    missing_tags: list[str]
    source_counts: dict[str, int]
    split_counts: dict[str, int]
    text_mismatch_count: int
    sample_errors: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def audit_dataset_records(records: Iterable[dict[str, Any]]) -> DatasetAuditReport:
    """Audit a collection of dataset records for schema validity, balance, and text fidelity."""
    total = 0
    valid = 0
    invalid = 0
    neutral_untagged = 0
    total_duration = 0.0
    tag_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    split_counts: Counter[str] = Counter()
    text_mismatches = 0
    sample_errors: list[dict[str, Any]] = []

    for rec in records:
        total += 1
        tagged = str(rec.get("tagged_text", ""))
        plain_expected = str(rec.get("plain_text", "")).strip()
        duration = float(rec.get("duration_sec", 0.0) or 0.0)
        total_duration += duration
        source_counts[str(rec.get("source", "unknown"))] += 1
        split_counts[str(rec.get("split", "unspecified"))] += 1

        parsed = parse_tagged_text(tagged, strict_lifo=False)
        if parsed.validation.is_valid:
            valid += 1
        else:
            invalid += 1
            if len(sample_errors) < 25:
                sample_errors.append(
                    {
                        "id": rec.get("id"),
                        "errors": parsed.validation.errors,
                        "tagged_text": tagged,
                    }
                )

        if not parsed.has_tags:
            neutral_untagged += 1

        for span in parsed.spans:
            tag_counts[span.tag] += 1

        if plain_expected:
            stripped = strip_tags(tagged)
            if stripped.lower().strip() != plain_expected.lower().strip():
                text_mismatches += 1
                if len(sample_errors) < 25:
                    sample_errors.append(
                        {
                            "id": rec.get("id"),
                            "errors": [f"Plain text mismatch: {stripped!r} != {plain_expected!r}"],
                            "tagged_text": tagged,
                        }
                    )

    missing_tags = [t for t in ALL_TAG_NAMES if tag_counts[t] == 0]
    neutral_ratio = (neutral_untagged / total) if total > 0 else 0.0

    return DatasetAuditReport(
        total_samples=total,
        valid_samples=valid,
        invalid_samples=invalid,
        neutral_untagged_samples=neutral_untagged,
        neutral_ratio=round(neutral_ratio, 4),
        total_duration_sec=round(total_duration, 2),
        tag_counts={t: tag_counts[t] for t in ALL_TAG_NAMES},
        missing_tags=missing_tags,
        source_counts=dict(source_counts),
        split_counts=dict(split_counts),
        text_mismatch_count=text_mismatches,
        sample_errors=sample_errors,
    )
