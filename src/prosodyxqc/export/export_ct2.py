"""Export merged ProsodyXQC Whisper model to CTranslate2 (Faster-Whisper) format.

Produces a fast local deployment artifact (~800 MB in int8) that retains all 20
registered atomic prosody tokens in `tokenizer.json` and `vocabulary.json`.
"""

from __future__ import annotations

import argparse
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

    cmd = [
        converter,
        "--model",
        str(src),
        "--output_dir",
        str(dst),
        "--quantization",
        quantization,
        "--copy_files",
        "tokenizer.json",
        "preprocessor_config.json",
        "added_tokens.json",
    ]
    if force:
        cmd.append("--force")

    print(f"[ProsodyXQC] Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)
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
