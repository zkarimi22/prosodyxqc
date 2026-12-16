"""Tests for ProsodyXQC inline tag schema, parser, canonicalizer, and auditor."""

from prosodyxqc.schema.tags import (
    ALL_SPECIAL_TOKENS,
    canonicalize_tagged_text,
    parse_tagged_text,
    render_segment_tags,
    strip_tags,
    validate_tagged_text,
)
from prosodyxqc.schema.validator import audit_dataset_records


def test_special_token_count_is_20():
    assert len(ALL_SPECIAL_TOKENS) == 20
    assert len(set(ALL_SPECIAL_TOKENS)) == 20
    assert "[whisper]" in ALL_SPECIAL_TOKENS
    assert "[/frustrated]" in ALL_SPECIAL_TOKENS
    assert "<emphasis>" in ALL_SPECIAL_TOKENS
    assert "</emphasis>" in ALL_SPECIAL_TOKENS


def test_parse_brief_example_fifo_and_canonicalize_lifo():
    brief_example = (
        "[calm] I told you to check the deployment logs, [/calm] "
        "[loud][frustrated] why is the webhook still failing?! [/loud][/frustrated]"
    )
    parsed = parse_tagged_text(brief_example, strict_lifo=False)
    assert parsed.validation.is_valid
    assert len(parsed.validation.warnings) == 1
    assert parsed.plain_text == "I told you to check the deployment logs, why is the webhook still failing?!"
    assert {s.tag for s in parsed.spans} == {"calm", "loud", "frustrated"}

    strict_val = validate_tagged_text(brief_example, strict_lifo=True)
    assert not strict_val.is_valid

    canonical = canonicalize_tagged_text(brief_example, close_order="lifo")
    assert canonical.endswith("[/frustrated][/loud]")
    assert validate_tagged_text(canonical, strict_lifo=True).is_valid


def test_emphasis_and_neutral_stripping():
    txt = "Update <emphasis>production</emphasis>, not staging."
    parsed = parse_tagged_text(txt, strict_lifo=True)
    assert parsed.validation.is_valid
    assert parsed.emphasized_words() == ["production"]
    assert strip_tags(txt) == "Update production, not staging."

    neutral = "Summarize this quarterly report."
    p_neut = parse_tagged_text(neutral, strict_lifo=True)
    assert p_neut.validation.is_valid
    assert not p_neut.has_tags


def test_invalid_schema_cases():
    # Unclosed tag
    assert not validate_tagged_text("[loud] Hello world").is_valid
    # Unknown tag
    assert not validate_tagged_text("[sarcastic] Great job [/sarcastic]").is_valid
    # Overlapping same category
    assert not validate_tagged_text("[loud][shout] Stop! [/shout][/loud]").is_valid
    # Empty span
    assert not validate_tagged_text("[whisper]   [/whisper]").is_valid
    # Emphasis wrapping intensity
    assert not validate_tagged_text("<emphasis>[loud] Stop [/loud]</emphasis>").is_valid


def test_render_segment_tags_and_audit():
    assert render_segment_tags("Plain text.") == "Plain text."
    rendered = render_segment_tags("Stop now!", intensity="shout", emotion="urgent")
    assert rendered == "[shout][urgent] Stop now! [/urgent][/shout]"

    records = [
        {"id": "1", "plain_text": "Plain text.", "tagged_text": "Plain text.", "duration_sec": 2.0, "source": "s"},
        {"id": "2", "plain_text": "Stop now!", "tagged_text": rendered, "duration_sec": 1.5, "source": "s"},
    ]
    report = audit_dataset_records(records)
    assert report.total_samples == 2
    assert report.valid_samples == 2
    assert report.neutral_untagged_samples == 1
    assert report.text_mismatch_count == 0
