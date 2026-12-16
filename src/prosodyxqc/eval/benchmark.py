"""End-to-end benchmark runner for evaluating models or acoustic baselines on test splits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

from prosodyxqc.audio.features import SpeakerBaseline
from prosodyxqc.audio.io import TARGET_SAMPLE_RATE, load_audio
from prosodyxqc.eval.metrics import evaluate_predictions, format_report_markdown
from prosodyxqc.pipeline.splicer import ProsodySplicer
from prosodyxqc.schema.tags import strip_tags
from prosodyxqc.training.dataset import load_jsonl_manifest


def run_benchmark(
    test_manifest: Path,
    project_root: Path = Path("."),
    predictions_jsonl: Optional[Path] = None,
    mode: str = "acoustic_oracle_text",
    out_markdown: Optional[Path] = None,
    out_json: Optional[Path] = None,
) -> dict:
    """Evaluate predictions (or built-in baselines) against a ground-truth test manifest.

    Modes (when predictions_jsonl is not supplied):
    - `plain_stt_baseline`: Standard STT with zero prosody tags (0% tag F1, 0% WER upper bound).
    - `acoustic_oracle_text`: Offline acoustic DSP splicer over test audio (measures pure acoustic
      baseline before LoRA fine-tuning).
    """
    records = load_jsonl_manifest(test_manifest)
    references = [str(r["tagged_text"]) for r in records]
    predictions: list[str] = []

    if predictions_jsonl is not None:
        pred_rows = load_jsonl_manifest(predictions_jsonl)
        pred_by_id = {str(r["id"]): str(r["predicted_text"]) for r in pred_rows}
        for r in records:
            predictions.append(pred_by_id.get(str(r["id"]), ""))
        title = f"ProsodyXQC Benchmark ({predictions_jsonl.name})"
    elif mode == "plain_stt_baseline":
        predictions = [strip_tags(ref) for ref in references]
        title = "ProsodyXQC Baseline: Standard STT (No Prosody Tags)"
    elif mode == "acoustic_oracle_text":
        splicer = ProsodySplicer()
        default_baseline = SpeakerBaseline(speaker_id="global", rms_dbfs=-22.0, f0_median_hz=165.0)
        for r in records:
            audio_p = Path(r["audio_path"])
            if not audio_p.is_absolute():
                audio_p = project_root / audio_p
            wav, sr = load_audio(audio_p, target_sr=TARGET_SAMPLE_RATE)
            spliced = splicer.label_utterance(
                sample_id=str(r["id"]),
                audio=wav,
                sr=sr,
                plain_text=str(r["plain_text"]),
                audio_path=str(audio_p),
                speaker_id=str(r.get("speaker_id", "spk")),
                baseline=default_baseline,
                is_neutral_control=False,
            )
            predictions.append(spliced.tagged_text)
        title = "ProsodyXQC Pre-Fine-Tuning Baseline: Pure Acoustic DSP Splicer"
    else:
        raise ValueError(f"Unknown benchmark mode: {mode!r}")

    report = evaluate_predictions(references=references, predictions=predictions)
    md = format_report_markdown(report, title=title)

    if out_markdown is not None:
        out_markdown.parent.mkdir(parents=True, exist_ok=True)
        out_markdown.write_text(md, encoding="utf-8")
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")

    return {"report": report.to_dict(), "markdown": md}


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark ProsodyXQC predictions against a test manifest.")
    parser.add_argument("--test-manifest", type=Path, default=Path("data/processed/test.jsonl"))
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--predictions", type=Path, default=None)
    parser.add_argument("--mode", default="acoustic_oracle_text", choices=["plain_stt_baseline", "acoustic_oracle_text"])
    parser.add_argument("--out-md", type=Path, default=Path("reports/eval_baseline_report.md"))
    parser.add_argument("--out-json", type=Path, default=Path("reports/eval_baseline_report.json"))
    args = parser.parse_args()

    res = run_benchmark(
        test_manifest=args.test_manifest,
        project_root=args.project_root,
        predictions_jsonl=args.predictions,
        mode=args.mode,
        out_markdown=args.out_md,
        out_json=args.out_json,
    )
    print(res["markdown"])


if __name__ == "__main__":
    main()
