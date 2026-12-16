"""Evaluation metrics for Prosody-Aware STT: WER, Tag F1, Emphasis F1, Span IoU, Hallucination Rate."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Sequence

from jiwer import wer as compute_wer

from prosodyxqc.schema.tags import (
    ALL_TAG_NAMES,
    EMOTION_TAGS,
    EMPHASIS_TAG,
    INTENSITY_TAGS,
    TagSpan,
    parse_tagged_text,
    strip_tags,
)


@dataclass
class PerTagMetrics:
    tag: str
    support: int
    predicted: int
    true_positives: int
    precision: float
    recall: float
    f1: float


@dataclass
class EvaluationReport:
    num_samples: int
    plain_wer: float
    normalized_wer: float
    tag_micro_precision: float
    tag_micro_recall: float
    tag_micro_f1: float
    tag_macro_f1: float
    intensity_f1: float
    emotion_f1: float
    emphasis_f1: float
    mean_span_iou: float
    neutral_samples: int
    neutral_hallucination_rate: float
    grammar_validity_rate: float
    per_tag: dict[str, PerTagMetrics]

    def to_dict(self) -> dict:
        d = asdict(self)
        return d


def _normalize_text(text: str) -> str:
    lowered = text.lower()
    cleaned = re.sub(r"[^a-z0-9'\s]", " ", lowered)
    return re.sub(r"\s+", " ", cleaned).strip()


def _prf(tp: int, pred: int, ref: int) -> tuple[float, float, float]:
    prec = tp / pred if pred > 0 else (1.0 if ref == 0 else 0.0)
    rec = tp / ref if ref > 0 else (1.0 if pred == 0 else 0.0)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return (round(prec, 4), round(rec, 4), round(f1, 4))


def _span_word_iou(a: TagSpan, b: TagSpan) -> float:
    a_set = set(range(a.word_start, max(a.word_start + 1, a.word_end)))
    b_set = set(range(b.word_start, max(b.word_start + 1, b.word_end)))
    union = a_set | b_set
    if not union:
        return 1.0
    return len(a_set & b_set) / len(union)


def evaluate_predictions(
    references: Sequence[str],
    predictions: Sequence[str],
) -> EvaluationReport:
    """Compute complete Prosody-STT metrics across paired reference and predicted transcripts."""
    if len(references) != len(predictions):
        raise ValueError(f"Mismatched lengths: {len(references)} references vs {len(predictions)} predictions")
    n = len(references)
    if n == 0:
        return EvaluationReport(
            num_samples=0,
            plain_wer=0.0,
            normalized_wer=0.0,
            tag_micro_precision=0.0,
            tag_micro_recall=0.0,
            tag_micro_f1=0.0,
            tag_macro_f1=0.0,
            intensity_f1=0.0,
            emotion_f1=0.0,
            emphasis_f1=0.0,
            mean_span_iou=0.0,
            neutral_samples=0,
            neutral_hallucination_rate=0.0,
            grammar_validity_rate=1.0,
            per_tag={},
        )

    ref_plain: list[str] = []
    pred_plain: list[str] = []
    ref_norm: list[str] = []
    pred_norm: list[str] = []

    tp_per_tag: Counter[str] = Counter()
    ref_per_tag: Counter[str] = Counter()
    pred_per_tag: Counter[str] = Counter()

    emph_tp = 0
    emph_ref = 0
    emph_pred = 0

    span_ious: list[float] = []
    neutral_total = 0
    neutral_hallucinated = 0
    valid_grammar_count = 0

    for ref_raw, pred_raw in zip(references, predictions):
        ref_p = parse_tagged_text(ref_raw, strict_lifo=False)
        pred_p = parse_tagged_text(pred_raw, strict_lifo=False)

        if pred_p.validation.is_valid:
            valid_grammar_count += 1

        rp = strip_tags(ref_raw)
        pp = strip_tags(pred_raw)
        ref_plain.append(rp if rp else " ")
        pred_plain.append(pp if pp else " ")
        rn = _normalize_text(rp)
        pn = _normalize_text(pp)
        ref_norm.append(rn if rn else " ")
        pred_norm.append(pn if pn else " ")

        # Neutral hallucination tracking
        if not ref_p.has_tags:
            neutral_total += 1
            if pred_p.has_tags:
                neutral_hallucinated += 1

        # Utterance-level tag multiset matching (for intensity + emotion + emphasis spans)
        ref_tag_counts = Counter(s.tag for s in ref_p.spans)
        pred_tag_counts = Counter(s.tag for s in pred_p.spans)
        for tag in ALL_TAG_NAMES:
            r_c = ref_tag_counts[tag]
            p_c = pred_tag_counts[tag]
            ref_per_tag[tag] += r_c
            pred_per_tag[tag] += p_c
            tp_per_tag[tag] += min(r_c, p_c)

        # Word-level emphasis matching (normalized emphasized word tokens)
        ref_emph_words = Counter(_normalize_text(w) for w in ref_p.emphasized_words() if _normalize_text(w))
        pred_emph_words = Counter(_normalize_text(w) for w in pred_p.emphasized_words() if _normalize_text(w))
        emph_ref += sum(ref_emph_words.values())
        emph_pred += sum(pred_emph_words.values())
        for w, cnt in ref_emph_words.items():
            emph_tp += min(cnt, pred_emph_words[w])

        # Span boundary IoU for matching tag types
        for tag in set(ref_tag_counts.keys()) & set(pred_tag_counts.keys()):
            r_spans = [s for s in ref_p.spans if s.tag == tag]
            p_spans = [s for s in pred_p.spans if s.tag == tag]
            used_p: set[int] = set()
            for rs in r_spans:
                best_iou = 0.0
                best_idx = -1
                for idx, ps in enumerate(p_spans):
                    if idx in used_p:
                        continue
                    iou = _span_word_iou(rs, ps)
                    if iou >= best_iou:
                        best_iou = iou
                        best_idx = idx
                if best_idx >= 0:
                    used_p.add(best_idx)
                    span_ious.append(best_iou)

    plain_wer = float(compute_wer(ref_plain, pred_plain))
    norm_wer = float(compute_wer(ref_norm, pred_norm))

    per_tag: dict[str, PerTagMetrics] = {}
    for tag in ALL_TAG_NAMES:
        p, r, f1 = _prf(tp_per_tag[tag], pred_per_tag[tag], ref_per_tag[tag])
        per_tag[tag] = PerTagMetrics(
            tag=tag,
            support=ref_per_tag[tag],
            predicted=pred_per_tag[tag],
            true_positives=tp_per_tag[tag],
            precision=p,
            recall=r,
            f1=f1,
        )

    total_tp = sum(tp_per_tag.values())
    total_pred = sum(pred_per_tag.values())
    total_ref = sum(ref_per_tag.values())
    micro_p, micro_r, micro_f1 = _prf(total_tp, total_pred, total_ref)

    supported_tags = [m.f1 for m in per_tag.values() if m.support > 0]
    macro_f1 = round(sum(supported_tags) / len(supported_tags), 4) if supported_tags else 0.0

    _, _, intensity_f1 = _prf(
        sum(tp_per_tag[t] for t in INTENSITY_TAGS),
        sum(pred_per_tag[t] for t in INTENSITY_TAGS),
        sum(ref_per_tag[t] for t in INTENSITY_TAGS),
    )
    _, _, emotion_f1 = _prf(
        sum(tp_per_tag[t] for t in EMOTION_TAGS),
        sum(pred_per_tag[t] for t in EMOTION_TAGS),
        sum(ref_per_tag[t] for t in EMOTION_TAGS),
    )
    _, _, emphasis_f1 = _prf(emph_tp, emph_pred, emph_ref)

    mean_iou = round(sum(span_ious) / len(span_ious), 4) if span_ious else 0.0
    halluc_rate = round(neutral_hallucinated / neutral_total, 4) if neutral_total > 0 else 0.0
    grammar_rate = round(valid_grammar_count / n, 4)

    return EvaluationReport(
        num_samples=n,
        plain_wer=round(plain_wer, 4),
        normalized_wer=round(norm_wer, 4),
        tag_micro_precision=micro_p,
        tag_micro_recall=micro_r,
        tag_micro_f1=micro_f1,
        tag_macro_f1=macro_f1,
        intensity_f1=intensity_f1,
        emotion_f1=emotion_f1,
        emphasis_f1=emphasis_f1,
        mean_span_iou=mean_iou,
        neutral_samples=neutral_total,
        neutral_hallucination_rate=halluc_rate,
        grammar_validity_rate=grammar_rate,
        per_tag=per_tag,
    )


def format_report_markdown(report: EvaluationReport, title: str = "ProsodyXQC Evaluation Report") -> str:
    """Render an EvaluationReport as a clean GitHub-Flavored Markdown table."""
    lines = [
        f"# {title}",
        "",
        "## Headline Metrics",
        "",
        "| Metric | Value |",
        "| :--- | :---: |",
        f"| Samples Evaluated | {report.num_samples} |",
        f"| **Plain WER** (tags stripped) | **{report.plain_wer * 100:.2f}%** |",
        f"| **Normalized WER** (lower, no punct) | **{report.normalized_wer * 100:.2f}%** |",
        f"| **Tag Micro-F1** (P / R / F1) | {report.tag_micro_precision:.3f} / {report.tag_micro_recall:.3f} / **{report.tag_micro_f1:.3f}** |",
        f"| **Tag Macro-F1** (supported classes) | **{report.tag_macro_f1:.3f}** |",
        f"| Intensity F1 (`whisper/calm/loud/shout`) | {report.intensity_f1:.3f} |",
        f"| Emotion F1 (`excited/frustrated/angry/sad/urgent`) | {report.emotion_f1:.3f} |",
        f"| Word Emphasis F1 (`<emphasis>`) | {report.emphasis_f1:.3f} |",
        f"| Mean Span Boundary IoU | {report.mean_span_iou:.3f} |",
        f"| Neutral Hallucination Rate ({report.neutral_samples} neutral clips) | **{report.neutral_hallucination_rate * 100:.2f}%** |",
        f"| Tag Grammar Validity Rate | **{report.grammar_validity_rate * 100:.2f}%** |",
        "",
        "## Per-Tag Breakdown",
        "",
        "| Tag | Support | Predicted | TP | Precision | Recall | F1 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for tag, m in report.per_tag.items():
        lines.append(
            f"| `{tag}` | {m.support} | {m.predicted} | {m.true_positives} | "
            f"{m.precision:.3f} | {m.recall:.3f} | **{m.f1:.3f}** |"
        )
    lines.append("")
    return "\n".join(lines)
