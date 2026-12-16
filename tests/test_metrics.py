"""Tests for evaluation metrics: WER, Tag F1, Emphasis F1, Span IoU, Neutral Hallucination Rate."""

from prosodyxqc.eval.metrics import evaluate_predictions, format_report_markdown


def test_perfect_predictions_metrics():
    refs = [
        "[calm] Check the logs, [/calm] [loud][frustrated] why is it <emphasis>still</emphasis> failing?! [/frustrated][/loud]",
        "Summarize this markdown table.",
        "[whisper] Keep this secret for now. [/whisper]",
    ]
    report = evaluate_predictions(refs, refs)
    assert report.plain_wer == 0.0
    assert report.normalized_wer == 0.0
    assert report.tag_micro_f1 == 1.0
    assert report.tag_macro_f1 == 1.0
    assert report.emphasis_f1 == 1.0
    assert report.mean_span_iou == 1.0
    assert report.neutral_hallucination_rate == 0.0
    assert report.grammar_validity_rate == 1.0


def test_plain_stt_baseline_and_neutral_hallucination():
    refs = [
        "[loud][urgent] Stop the <emphasis>migration</emphasis> right now! [/urgent][/loud]",
        "Write a Python function to parse dates.",
        "Explain cosine learning rate decay.",
    ]
    preds = [
        "Stop the migration right now!",  # Missed all tags, 0 WER
        "[excited] Write a Python function to parse dates. [/excited]",  # Hallucinated tag on neutral!
        "Explain cosine learning rate decay.",
    ]
    report = evaluate_predictions(refs, preds)
    assert report.plain_wer == 0.0
    assert report.tag_micro_f1 == 0.0
    assert report.neutral_samples == 2
    assert report.neutral_hallucination_rate == 0.5
    md = format_report_markdown(report)
    assert "Plain WER" in md
    assert "Neutral Hallucination Rate" in md
