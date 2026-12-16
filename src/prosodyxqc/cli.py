"""Unified CLI entrypoint for ProsodyXQC (`prosodyxqc <subcommand>`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from prosodyxqc.eval.benchmark import run_benchmark
from prosodyxqc.inference.dictate_cli import run_dictate_cli
from prosodyxqc.schema.tags import ALL_SPECIAL_TOKENS, parse_tagged_text
from prosodyxqc.schema.validator import audit_dataset_records
from prosodyxqc.training.dataset import load_jsonl_manifest


def _cmd_audit(args: argparse.Namespace) -> None:
    records = load_jsonl_manifest(Path(args.manifest))
    report = audit_dataset_records(records)
    print(json.dumps(report.to_dict(), indent=2))
    if report.invalid_samples > 0 or report.text_mismatch_count > 0:
        raise SystemExit(1)


def _cmd_eval(args: argparse.Namespace) -> None:
    res = run_benchmark(
        test_manifest=Path(args.test_manifest),
        project_root=Path(args.project_root),
        predictions_jsonl=Path(args.predictions) if args.predictions else None,
        mode=args.mode,
        out_markdown=Path(args.out_md) if args.out_md else None,
        out_json=Path(args.out_json) if args.out_json else None,
    )
    print(res["markdown"])


def _cmd_validate_text(args: argparse.Namespace) -> None:
    parsed = parse_tagged_text(args.text, strict_lifo=args.strict_lifo)
    out = {
        "is_valid": parsed.validation.is_valid,
        "errors": parsed.validation.errors,
        "warnings": parsed.validation.warnings,
        "plain_text": parsed.plain_text,
        "spans": [
            {
                "tag": s.tag,
                "category": s.category,
                "word_range": [s.word_start, s.word_end],
                "text": s.text,
            }
            for s in parsed.spans
        ],
    }
    print(json.dumps(out, indent=2))
    if not parsed.validation.is_valid:
        raise SystemExit(1)


def _cmd_tokens(_: argparse.Namespace) -> None:
    print(json.dumps({"count": len(ALL_SPECIAL_TOKENS), "tokens": list(ALL_SPECIAL_TOKENS)}, indent=2))


def _cmd_train(args: argparse.Namespace) -> None:
    if args.backbone == "whisper":
        from prosodyxqc.training.lora_whisper import train_whisper_lora

        train_whisper_lora(
            config_path=args.config,
            project_root=args.project_root,
            max_steps_override=args.max_steps,
            output_dir_override=args.output_dir,
        )
    else:
        from prosodyxqc.training.lora_qwen2_audio import train_qwen2_audio_lora

        train_qwen2_audio_lora(config_path=args.config, project_root=args.project_root)


def _cmd_merge(args: argparse.Namespace) -> None:
    from prosodyxqc.export.merge_lora import merge_whisper_lora_adapter

    merge_whisper_lora_adapter(args.base_model, args.adapter_dir, args.output_dir, args.dtype)


def _cmd_export_ct2(args: argparse.Namespace) -> None:
    from prosodyxqc.export.export_ct2 import export_to_ctranslate2

    export_to_ctranslate2(args.merged_dir, args.output_dir, args.quantization)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="prosodyxqc",
        description="Prosody-Aware Speech-to-Text (STT) for LLM Dictation",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_tok = sub.add_parser("tokens", help="List all 20 registered atomic prosody special tokens")
    p_tok.set_defaults(func=_cmd_tokens)

    p_val = sub.add_parser("validate-text", help="Parse and validate a tagged transcript string")
    p_val.add_argument("text", type=str)
    p_val.add_argument("--strict-lifo", action="store_true")
    p_val.set_defaults(func=_cmd_validate_text)

    p_aud = sub.add_parser("audit", help="Audit a JSONL dataset manifest for schema validity and tag balance")
    p_aud.add_argument("--manifest", default="data/processed/manifest.jsonl")
    p_aud.set_defaults(func=_cmd_audit)

    p_ev = sub.add_parser("eval", help="Evaluate predictions or baseline on a test manifest")
    p_ev.add_argument("--test-manifest", default="data/processed/test.jsonl")
    p_ev.add_argument("--project-root", default=".")
    p_ev.add_argument("--predictions", default=None)
    p_ev.add_argument("--mode", default="acoustic_oracle_text", choices=["plain_stt_baseline", "acoustic_oracle_text"])
    p_ev.add_argument("--out-md", default=None)
    p_ev.add_argument("--out-json", default=None)
    p_ev.set_defaults(func=_cmd_eval)

    p_tr = sub.add_parser("train", help="Run dual encoder+decoder LoRA fine-tuning (GPU required)")
    p_tr.add_argument("--backbone", default="whisper", choices=["whisper", "qwen2_audio"])
    p_tr.add_argument("--config", default="configs/whisper_turbo_lora.yaml")
    p_tr.add_argument("--project-root", default=".")
    p_tr.add_argument("--max-steps", type=int, default=-1)
    p_tr.add_argument("--output-dir", default=None)
    p_tr.set_defaults(func=_cmd_train)

    p_mg = sub.add_parser("merge", help="Merge LoRA adapter + embeddings into standalone HF model")
    p_mg.add_argument("--base-model", default="openai/whisper-large-v3-turbo")
    p_mg.add_argument("--adapter-dir", required=True)
    p_mg.add_argument("--output-dir", default="merged_model")
    p_mg.add_argument("--dtype", default="float16")
    p_mg.set_defaults(func=_cmd_merge)

    p_ct2 = sub.add_parser("export-ct2", help="Export merged Whisper model to CTranslate2 / Faster-Whisper")
    p_ct2.add_argument("--merged-dir", default="merged_model")
    p_ct2.add_argument("--output-dir", default="ct2_model")
    p_ct2.add_argument("--quantization", default="int8_float16")
    p_ct2.set_defaults(func=_cmd_export_ct2)

    p_dic = sub.add_parser("dictate", help="Transcribe audio or live mic with prosody tags (+ optional LLM reply)")
    p_dic.add_argument("--audio", default=None, help="Audio file path (.wav/.mp3/.flac)")
    p_dic.add_argument("--mic", action="store_true", help="Record from default microphone")
    p_dic.add_argument("--seconds", type=float, default=5.0, help="Mic recording duration")
    p_dic.add_argument("--model", default=None, help="Path to CT2 dir, merged HF dir, or LoRA adapter dir")
    p_dic.add_argument("--backend", default="auto", choices=["auto", "faster_whisper", "hf_transformers", "acoustic_preview"])
    p_dic.add_argument("--device", default="auto")
    p_dic.add_argument("--preview-text", default=None, help="Optional plain text for offline acoustic preview mode")
    p_dic.add_argument("--llm-model", default=None, help="Optional downstream LLM model to forward dictation to")
    p_dic.add_argument("--llm-base-url", default=None, help="Optional OpenAI-compatible base URL (e.g. Ollama)")
    p_dic.add_argument("--prompt-profile", default="standard", choices=["minimal", "standard", "coding"])
    p_dic.add_argument("--json", action="store_true")
    p_dic.set_defaults(func=run_dictate_cli)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
