"""Canonical inline prosody tag schema (v1.0) for ProsodyXQC.

Design goals:
1. Token efficiency: Every open/close tag is registered as a single atomic special
   token (20 tokens total), avoiding BPE fragmentation.
2. Zero overhead on neutral speech: Standard conversational speech emits NO tags.
3. Orthogonal dimensions:
   - Intensity / Loudness: [whisper], [calm], [loud], [shout]
   - Emotion / Affect:     [excited], [frustrated], [angry], [sad], [urgent]
   - Word-level stress:    <emphasis>word</emphasis>
4. Canonical nesting: Outer=Intensity, Middle=Emotion, Inner=Emphasis.
   Parser accepts both strict LIFO closing (`[loud][frustrated]...[/frustrated][/loud]`)
   and parallel FIFO closing (`[loud][frustrated]...[/loud][/frustrated]`) while
   canonical output defaults to strict LIFO.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable, Literal, Optional, Sequence

INTENSITY_TAGS: tuple[str, ...] = ("whisper", "calm", "loud", "shout")
EMOTION_TAGS: tuple[str, ...] = ("excited", "frustrated", "angry", "sad", "urgent")
EMPHASIS_TAG: str = "emphasis"

ALL_TAG_NAMES: tuple[str, ...] = INTENSITY_TAGS + EMOTION_TAGS + (EMPHASIS_TAG,)


def open_token(tag: str) -> str:
    if tag == EMPHASIS_TAG:
        return "<emphasis>"
    if tag in INTENSITY_TAGS or tag in EMOTION_TAGS:
        return f"[{tag}]"
    raise ValueError(f"Unknown prosody tag: {tag!r}")


def close_token(tag: str) -> str:
    if tag == EMPHASIS_TAG:
        return "</emphasis>"
    if tag in INTENSITY_TAGS or tag in EMOTION_TAGS:
        return f"[/{tag}]"
    raise ValueError(f"Unknown prosody tag: {tag!r}")


def tag_category(tag: str) -> Literal["intensity", "emotion", "emphasis"]:
    if tag in INTENSITY_TAGS:
        return "intensity"
    if tag in EMOTION_TAGS:
        return "emotion"
    if tag == EMPHASIS_TAG:
        return "emphasis"
    raise ValueError(f"Unknown prosody tag: {tag!r}")


OPENING_TOKENS: tuple[str, ...] = tuple(open_token(t) for t in ALL_TAG_NAMES)
CLOSING_TOKENS: tuple[str, ...] = tuple(close_token(t) for t in ALL_TAG_NAMES)

# Ordered list of all 20 atomic special tokens registered in Whisper / Audio-LLM tokenizers.
ALL_SPECIAL_TOKENS: tuple[str, ...] = tuple(
    tok for tag in ALL_TAG_NAMES for tok in (open_token(tag), close_token(tag))
)

# Semantic initialization phrases for newly added special tokens so LoRA training
# starts from meaningful regions of the decoder embedding space instead of random noise.
TAG_SEMANTIC_SEEDS: dict[str, str] = {
    "[whisper]": "whisper softly quiet",
    "[/whisper]": "end whisper",
    "[calm]": "calm steady tone",
    "[/calm]": "end calm",
    "[loud]": "loud raised voice",
    "[/loud]": "end loud",
    "[shout]": "shout yell loud",
    "[/shout]": "end shout",
    "[excited]": "excited enthusiastic happy",
    "[/excited]": "end excited",
    "[frustrated]": "frustrated annoyed exasperated",
    "[/frustrated]": "end frustrated",
    "[angry]": "angry mad furious",
    "[/angry]": "end angry",
    "[sad]": "sad quiet sorrowful",
    "[/sad]": "end sad",
    "[urgent]": "urgent hurry critical",
    "[/urgent]": "end urgent",
    "<emphasis>": "stressed emphasized word",
    "</emphasis>": "end emphasis",
}

_TOKEN_TO_INFO: dict[str, tuple[str, bool]] = {}
for _tag in ALL_TAG_NAMES:
    _TOKEN_TO_INFO[open_token(_tag)] = (_tag, True)
    _TOKEN_TO_INFO[close_token(_tag)] = (_tag, False)

# Matches any valid prosody tag token OR malformed bracket/angle tag-like artifacts.
_VALID_TAG_REGEX = re.compile(
    "|".join(re.escape(tok) for tok in sorted(ALL_SPECIAL_TOKENS, key=len, reverse=True))
)
_ANY_BRACKET_TAG_REGEX = re.compile(r"\[/?[a-zA-Z_][a-zA-Z0-9_-]*\]|</?emphasis>")
_WHITESPACE_REGEX = re.compile(r"\s+")


@dataclass(frozen=True)
class TagSpan:
    """A prosody tag span indexed over character offsets in the stripped plain text."""

    tag: str
    category: Literal["intensity", "emotion", "emphasis"]
    char_start: int
    char_end: int
    word_start: int
    word_end: int
    text: str


@dataclass
class ValidationResult:
    """Result of validating a prosody-tagged transcript against schema v1.0."""

    is_valid: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass
class ParsedTranscript:
    """Structured parse of a prosody-tagged transcript."""

    raw_text: str
    plain_text: str
    words: list[str]
    spans: list[TagSpan]
    validation: ValidationResult

    @property
    def has_tags(self) -> bool:
        return len(self.spans) > 0

    def tags_by_category(self, category: str) -> list[TagSpan]:
        return [s for s in self.spans if s.category == category]

    def emphasized_words(self) -> list[str]:
        return [s.text for s in self.spans if s.tag == EMPHASIS_TAG]


def strip_tags(text: str, collapse_whitespace: bool = True) -> str:
    """Remove all registered prosody tags and return clean plain text."""
    stripped = _VALID_TAG_REGEX.sub(" ", text)
    if collapse_whitespace:
        stripped = _WHITESPACE_REGEX.sub(" ", stripped).strip()
        # Clean stray spaces before punctuation introduced by tag removal
        stripped = re.sub(r"\s+([,.;:!?])", r"\1", stripped)
    return stripped


def _char_to_word_range(plain_text: str, char_start: int, char_end: int) -> tuple[int, int]:
    """Map character offsets in plain_text to inclusive-exclusive word indices."""
    words_with_offsets = [(m.start(), m.end()) for m in re.finditer(r"\S+", plain_text)]
    if not words_with_offsets:
        return (0, 0)
    w_start = len(words_with_offsets)
    w_end = 0
    for idx, (ws, we) in enumerate(words_with_offsets):
        if we > char_start and ws < char_end:
            w_start = min(w_start, idx)
            w_end = max(w_end, idx + 1)
    if w_start > w_end:
        return (0, 0)
    return (w_start, w_end)


def parse_tagged_text(text: str, strict_lifo: bool = False) -> ParsedTranscript:
    """Parse a prosody-tagged string into plain text, spans, and validation diagnostics.

    Args:
        text: Transcript string possibly containing inline prosody tags.
        strict_lifo: If True, parallel FIFO closing order (`[loud][frustrated]...[/loud][/frustrated]`)
            is flagged as an error; if False (default), it is parsed cleanly and logged as a warning.
    """
    errors: list[str] = []
    warnings: list[str] = []

    # Check for unknown tag-like tokens first
    for m in _ANY_BRACKET_TAG_REGEX.finditer(text):
        tok = m.group(0)
        if tok not in _TOKEN_TO_INFO:
            errors.append(f"Unknown or unregistered tag token: {tok!r}")

    plain_parts: list[str] = []
    plain_len = 0
    open_stack: list[tuple[str, int]] = []  # (tag_name, plain_char_start)
    raw_spans: list[tuple[str, int, int]] = []

    pos = 0
    for m in _VALID_TAG_REGEX.finditer(text):
        chunk = text[pos : m.start()]
        if chunk:
            plain_parts.append(chunk)
            plain_len += len(chunk)

        tok = m.group(0)
        tag, is_open = _TOKEN_TO_INFO[tok]
        cat = tag_category(tag)

        if is_open:
            # Check mutual exclusivity within category
            active_same_cat = [t for t, _ in open_stack if tag_category(t) == cat]
            if active_same_cat:
                errors.append(
                    f"Overlapping {cat} tags: {active_same_cat[0]!r} already open when {tag!r} opened"
                )
            # Check nesting order (emphasis must not wrap intensity/emotion)
            if any(t == EMPHASIS_TAG for t, _ in open_stack) and tag != EMPHASIS_TAG:
                errors.append(f"Invalid nesting: {tag!r} opened inside <emphasis>")
            open_stack.append((tag, plain_len))
        else:
            # Find matching open tag (top of stack for strict LIFO, else search stack for FIFO tolerance)
            match_idx: Optional[int] = None
            for i in range(len(open_stack) - 1, -1, -1):
                if open_stack[i][0] == tag:
                    match_idx = i
                    break
            if match_idx is None:
                errors.append(f"Unmatched closing tag: {tok!r}")
            else:
                if match_idx != len(open_stack) - 1:
                    msg = (
                        f"Non-LIFO closing order: {tok!r} closed while "
                        f"{[t for t, _ in open_stack[match_idx + 1 :]]} still open"
                    )
                    if strict_lifo:
                        errors.append(msg)
                    else:
                        warnings.append(msg)
                _, start_offset = open_stack.pop(match_idx)
                raw_spans.append((tag, start_offset, plain_len))

        pos = m.end()

    tail = text[pos:]
    if tail:
        plain_parts.append(tail)
        plain_len += len(tail)

    for unclosed_tag, _ in open_stack:
        errors.append(f"Unclosed tag: {open_token(unclosed_tag)!r}")

    raw_plain = "".join(plain_parts)

    # Normalize spacing while keeping accurate span text and word indices
    plain_text = _WHITESPACE_REGEX.sub(" ", raw_plain).strip()
    plain_text = re.sub(r"\s+([,.;:!?])", r"\1", plain_text)
    words = plain_text.split()

    # Build normalized character mapping from raw_plain to normalized plain_text
    # by tracking spans against raw_plain substrings and mapping to word ranges.
    spans: list[TagSpan] = []
    for tag, r_start, r_end in raw_spans:
        span_raw = raw_plain[r_start:r_end]
        span_clean = _WHITESPACE_REGEX.sub(" ", span_raw).strip()
        span_clean = re.sub(r"\s+([,.;:!?])", r"\1", span_clean)
        if not span_clean:
            errors.append(f"Empty tag span for {open_token(tag)}{close_token(tag)}")
            continue
        # Count words before r_start to locate word_start cleanly
        prefix_clean = _WHITESPACE_REGEX.sub(" ", raw_plain[:r_start]).strip()
        prefix_clean = re.sub(r"\s+([,.;:!?])", r"\1", prefix_clean)
        w_start = len(prefix_clean.split()) if prefix_clean else 0
        span_words = span_clean.split()
        w_end = min(len(words), w_start + len(span_words))

        # Approximate char offsets in normalized plain_text
        char_start = len(prefix_clean) + (1 if prefix_clean else 0)
        char_end = min(len(plain_text), char_start + len(span_clean))
        spans.append(
            TagSpan(
                tag=tag,
                category=tag_category(tag),
                char_start=char_start,
                char_end=char_end,
                word_start=w_start,
                word_end=w_end,
                text=span_clean,
            )
        )

    spans.sort(key=lambda s: (s.word_start, s.word_end, 0 if s.category == "intensity" else (1 if s.category == "emotion" else 2)))

    return ParsedTranscript(
        raw_text=text,
        plain_text=plain_text,
        words=words,
        spans=spans,
        validation=ValidationResult(is_valid=len(errors) == 0, errors=errors, warnings=warnings),
    )


def validate_tagged_text(text: str, strict_lifo: bool = False) -> ValidationResult:
    """Validate a tagged transcript string against schema v1.0."""
    return parse_tagged_text(text, strict_lifo=strict_lifo).validation


def render_segment_tags(
    text: str,
    intensity: Optional[str] = None,
    emotion: Optional[str] = None,
    close_order: Literal["lifo", "fifo"] = "lifo",
) -> str:
    """Wrap a segment string with canonical intensity and/or emotion tags.

    Neutral segments (`intensity=None, emotion=None`) are returned untagged.
    """
    clean = text.strip()
    if not clean:
        return ""
    active: list[str] = []
    if intensity is not None:
        if intensity not in INTENSITY_TAGS:
            raise ValueError(f"Invalid intensity tag: {intensity!r}")
        active.append(intensity)
    if emotion is not None:
        if emotion not in EMOTION_TAGS:
            raise ValueError(f"Invalid emotion tag: {emotion!r}")
        active.append(emotion)
    if not active:
        return clean

    opens = "".join(open_token(t) for t in active)
    closing_tags = list(reversed(active)) if close_order == "lifo" else active
    closes = "".join(close_token(t) for t in closing_tags)
    return f"{opens} {clean} {closes}"


def canonicalize_tagged_text(
    text: str,
    close_order: Literal["lifo", "fifo"] = "lifo",
) -> str:
    """Normalize whitespace and tag closing order on a valid tagged transcript.

    Converts parallel FIFO closing (e.g. `[loud][frustrated] ... [/loud][/frustrated]`)
    into canonical LIFO nesting (`[loud][frustrated] ... [/frustrated][/loud]`) or vice versa.
    """
    tokens = list(_VALID_TAG_REGEX.finditer(text))
    if not tokens:
        return _WHITESPACE_REGEX.sub(" ", text).strip()

    # Reconstruct token stream with canonical LIFO closing at adjacent close clusters
    out: list[str] = []
    open_stack: list[str] = []
    pos = 0
    i = 0
    while i < len(tokens):
        m = tokens[i]
        out.append(text[pos : m.start()])
        tok = m.group(0)
        tag, is_open = _TOKEN_TO_INFO[tok]
        if is_open:
            open_stack.append(tag)
            out.append(tok)
            pos = m.end()
            i += 1
        else:
            # Gather contiguous closing tags (separated only by optional whitespace)
            cluster_tags = [tag]
            j = i + 1
            last_end = m.end()
            while j < len(tokens):
                between = text[last_end : tokens[j].start()]
                next_tag, next_is_open = _TOKEN_TO_INFO[tokens[j].group(0)]
                if not next_is_open and between.strip() == "":
                    cluster_tags.append(next_tag)
                    last_end = tokens[j].end()
                    j += 1
                else:
                    break
            # Order closing cluster according to open_stack
            matched_in_stack_order = [t for t in open_stack if t in cluster_tags]
            remaining = [t for t in cluster_tags if t not in matched_in_stack_order]
            if close_order == "lifo":
                ordered = list(reversed(matched_in_stack_order)) + remaining
            else:
                ordered = matched_in_stack_order + remaining
            for t in matched_in_stack_order:
                # pop last occurrence
                for idx in range(len(open_stack) - 1, -1, -1):
                    if open_stack[idx] == t:
                        open_stack.pop(idx)
                        break
            out.append("".join(close_token(t) for t in ordered))
            pos = last_end
            i = j

    out.append(text[pos:])
    result = _WHITESPACE_REGEX.sub(" ", "".join(out)).strip()
    return result


def extract_tag_counts(texts: Iterable[str]) -> Counter[str]:
    """Count occurrences of every prosody tag across an iterable of tagged transcripts."""
    counts: Counter[str] = Counter()
    for text in texts:
        parsed = parse_tagged_text(text)
        for span in parsed.spans:
            counts[span.tag] += 1
    return counts
