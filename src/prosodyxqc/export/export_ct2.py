"""Export merged ProsodyXQC Whisper model to CTranslate2 (Faster-Whisper) format.

Produces a fast local deployment artifact (~800 MB in int8) that retains all 20
registered atomic prosody tokens in `tokenizer.json` and `vocabulary.json`.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path


def export_to_ctranslate2(
    merged_model_dir: str | Path,
    output_dir: str | Path,
    quantization: str = "int8_float16",
    force: bool = True,
) -> Path:
    """Convert a merged Hugging Face Whisper model to CTranslate2 format."""
    src = Path(merged_model_dir)
    dst = Path(output_dir)
    if not src.exists():
        raise FileNotFoundError(f"Merged model directory not found: {src}")

    converter = shutil.which("ct2-transformers-converter")
    if converter is None:
        raise RuntimeError(
            "ct2-transformers-converter not found. Install export dependencies: "
            "pip install ctranslate2 faster-whisper transformers"
        )

    # Ensure fast tokenizer.json exists (required by faster-whisper / CTranslate2)
    if not (src / "tokenizer.json").exists():
        try:
            from transformers import WhisperTokenizerFast  # type: ignore

            fast_tok = WhisperTokenizerFast.from_pretrained(str(src))
            fast_tok.save_pretrained(str(src))
        except Exception:
            pass

    copy_candidates = ["tokenizer.json", "preprocessor_config.json", "added_tokens.json"]
    copy_files = [f for f in copy_candidates if (src / f).exists()]

    cmd = [
        converter,
        "--model",
        str(src),
        "--output_dir",
        str(dst),
        "--quantization",
        quantization,
    ]
    if copy_files:
        cmd.extend(["--copy_files", *copy_files])
    if force:
        cmd.append("--force")

    print(f"[ProsodyXQC] Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)

    # CRITICAL for Whisper large-v3 / large-v3-turbo (128 mel bins):
    # faster-whisper defaults to 80 mel bins if `preprocessor_config.json` is missing from ct2_model/.
    # Transformers v5 may save it as `feature_extractor_config.json` or omit it.
    dst_preproc = dst / "preprocessor_config.json"
    if not dst_preproc.exists():
        if (src / "preprocessor_config.json").exists():
            shutil.copy2(src / "preprocessor_config.json", dst_preproc)
        elif (src / "feature_extractor_config.json").exists():
            shutil.copy2(src / "feature_extractor_config.json", dst_preproc)
        else:
            num_mels = 128
            cfg_path = src / "config.json"
            if cfg_path.exists():
                num_mels = int(json.loads(cfg_path.read_text(encoding="utf-8")).get("num_mel_bins", 128))
            dst_preproc.write_text(
                json.dumps(
                    {
                        "chunk_length": 30,
                        "feature_size": num_mels,
                        "hop_length": 160,
                        "n_fft": 400,
                        "n_samples": 480000,
                        "nb_max_frames": 3000,
                        "padding_side": "right",
                        "padding_value": 0.0,
                        "processor_class": "WhisperProcessor",
                        "return_attention_mask": False,
                        "sampling_rate": 16000,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            print(f"[ProsodyXQC] Wrote {dst_preproc} with feature_size={num_mels} for faster-whisper.")

    print(f"[ProsodyXQC] CTranslate2 model exported to {dst} (quantization={quantization})")
    return dst


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert merged ProsodyXQC Whisper model to CTranslate2.")
    parser.add_argument("--merged-dir", type=Path, default=Path("merged_model"))
    parser.add_argument("--output-dir", type=Path, default=Path("ct2_model"))
    parser.add_argument(
        "--quantization",
        default="int8_float16",
        choices=["float32", "float16", "bfloat16", "int8", "int8_float16", "int8_bfloat16"],
    )
    args = parser.parse_args()
    export_to_ctranslate2(args.merged_dir, args.output_dir, args.quantization)


if __name__ == "__main__":
    main()
