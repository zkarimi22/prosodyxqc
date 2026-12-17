"""Upload merged ProsodyXQC model, CTranslate2 weights, and MODEL_CARD.md to Hugging Face Hub."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional


def publish_to_huggingface(
    repo_id: str,
    merged_model_dir: str | Path,
    ct2_model_dir: Optional[str | Path] = None,
    model_card_path: Optional[str | Path] = Path("MODEL_CARD.md"),
    private: bool = False,
) -> str:
    """Create/update a Hugging Face model repository and upload release artifacts."""
    from huggingface_hub import HfApi  # type: ignore

    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)

    merged = Path(merged_model_dir)
    if merged.exists():
        print(f"[ProsodyXQC] Uploading merged HF model from {merged} to {repo_id}...")
        api.upload_folder(
            folder_path=str(merged),
            repo_id=repo_id,
            repo_type="model",
            commit_message="Upload merged ProsodyXQC Whisper LoRA weights & tokenizer",
        )

    if ct2_model_dir is not None and Path(ct2_model_dir).exists():
        print(f"[ProsodyXQC] Uploading CTranslate2 artifact from {ct2_model_dir} to {repo_id}/ct2...")
        api.upload_folder(
            folder_path=str(ct2_model_dir),
            path_in_repo="ct2",
            repo_id=repo_id,
            repo_type="model",
            commit_message="Upload CTranslate2 int8/fp16 quantized weights for Faster-Whisper",
        )

    if model_card_path is not None and Path(model_card_path).exists():
        print(f"[ProsodyXQC] Uploading README.md from {model_card_path}...")
        api.upload_file(
            path_or_fileobj=str(model_card_path),
            path_in_repo="README.md",
            repo_id=repo_id,
            repo_type="model",
            commit_message="Update Model Card",
        )

    eval_report = Path("reports/eval_finetuned_report.md")
    if eval_report.exists():
        print(f"[ProsodyXQC] Uploading benchmark report from {eval_report}...")
        api.upload_file(
            path_or_fileobj=str(eval_report),
            path_in_repo="eval_finetuned_report.md",
            repo_id=repo_id,
            repo_type="model",
            commit_message="Upload post-training evaluation report",
        )

    url = f"https://huggingface.co/{repo_id}"
    print(f"[ProsodyXQC] Published successfully: {url}")
    return url


def main() -> None:
    parser = argparse.ArgumentParser(description="Publish ProsodyXQC release artifacts to Hugging Face Hub.")
    parser.add_argument("--repo-id", required=True, help="e.g. your-username/prosodyxqc-whisper-large-v3-turbo")
    parser.add_argument("--merged-dir", type=Path, default=Path("merged_model"))
    parser.add_argument("--ct2-dir", type=Path, default=Path("ct2_model"))
    parser.add_argument("--model-card", type=Path, default=Path("MODEL_CARD.md"))
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args()
    publish_to_huggingface(
        repo_id=args.repo_id,
        merged_model_dir=args.merged_dir,
        ct2_model_dir=args.ct2_dir if args.ct2_dir.exists() else None,
        model_card_path=args.model_card,
        private=args.private,
    )


if __name__ == "__main__":
    main()
