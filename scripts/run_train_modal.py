#!/usr/bin/env python3
"""One-command serverless GPU fine-tuning on Modal (A100-40GB / L40S).

Prerequisites (local machine):
    pip install modal
    modal setup
    modal secret create huggingface-secret HF_TOKEN=hf_your_token_here

Run starter smoke fine-tune (~5-10 min, ~$0.40):
    modal run scripts/run_train_modal.py --mode starter

Run full-scale dataset build + LoRA fine-tune + merge + CT2 export (~2-4 hrs, ~$6-$14):
    modal run scripts/run_train_modal.py --mode full --hf-repo your-username/prosodyxqc-whisper-large-v3-turbo
"""

from __future__ import annotations

import modal

app = modal.App("prosodyxqc-lora-trainer")
vol = modal.Volume.from_name("prosodyxqc-artifacts", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "libsndfile1", "git")
    .pip_install(
        "torch>=2.3.0",
        "torchaudio>=2.3.0",
        "transformers>=4.46.0",
        "peft>=0.13.2",
        "datasets>=3.0.0",
        "accelerate>=1.0.1",
        "bitsandbytes>=0.44.1",
        "jiwer>=3.0.4",
        "soundfile>=0.12.1",
        "scipy>=1.11.4",
        "numpy>=1.26.4",
        "pyyaml>=6.0.2",
        "httpx>=0.27.0",
        "edge-tts>=6.1.12",
        "rich>=13.7.0",
        "ctranslate2>=4.5.0",
        "faster-whisper>=1.1.0",
        "huggingface-hub>=0.26.0",
        "tensorboard>=2.17.0",
    )
    .add_local_dir(".", remote_path="/workspace/prosodyxqc", ignore=[".venv", ".git", "__pycache__", "checkpoints"])
)


@app.function(
    image=image,
    gpu="A100-40GB",
    timeout=60 * 60 * 6,
    volumes={"/artifacts": vol},
    secrets=[modal.Secret.from_name("huggingface-secret", required=False)],
)
def run_gpu_pipeline(
    mode: str = "starter",
    config: str = "configs/whisper_turbo_lora.yaml",
    hf_repo: str = "",
) -> dict:
    import os
    import subprocess
    from pathlib import Path

    os.chdir("/workspace/prosodyxqc")
    subprocess.run(["pip", "install", "--no-deps", "-e", "."], check=True)

    if mode == "full":
        subprocess.run(
            [
                "python",
                "scripts/build_full_dataset.py",
                "--expresso-limit",
                "3000",
                "--librispeech-limit",
                "1500",
                "--packed-count",
                "1000",
                "--synth-passes",
                "4",
                "--aligner",
                "energy_vad",
                "--emotion-backend",
                "acoustic",
                "--out-dir",
                "/artifacts/data_full",
            ],
            check=True,
        )
        # Symlink full dataset into data/processed
        subprocess.run(["rm", "-rf", "data/processed"], check=True)
        subprocess.run(["ln", "-s", "/artifacts/data_full", "data/processed"], check=True)

    out_dir = f"/artifacts/checkpoints/{mode}"
    subprocess.run(
        [
            "prosodyxqc",
            "train",
            "--backbone",
            "whisper",
            "--config",
            config,
            "--output-dir",
            out_dir,
        ],
        check=True,
    )

    adapter_dir = Path(out_dir) / "final_adapter"
    merged_dir = Path(f"/artifacts/merged_{mode}")
    ct2_dir = Path(f"/artifacts/ct2_{mode}")

    subprocess.run(
        [
            "prosodyxqc",
            "merge",
            "--adapter-dir",
            str(adapter_dir),
            "--output-dir",
            str(merged_dir),
        ],
        check=True,
    )
    subprocess.run(
        [
            "prosodyxqc",
            "export-ct2",
            "--merged-dir",
            str(merged_dir),
            "--output-dir",
            str(ct2_dir),
            "--quantization",
            "int8_float16",
        ],
        check=True,
    )

    if hf_repo:
        subprocess.run(
            [
                "python",
                "-m",
                "prosodyxqc.export.publish_hf",
                "--repo-id",
                hf_repo,
                "--merged-dir",
                str(merged_dir),
                "--ct2-dir",
                str(ct2_dir),
            ],
            check=True,
        )

    vol.commit()
    return {
        "status": "complete",
        "adapter_dir": str(adapter_dir),
        "merged_dir": str(merged_dir),
        "ct2_dir": str(ct2_dir),
        "hf_repo": hf_repo or "(not uploaded)",
    }


@app.local_entrypoint()
def main(
    mode: str = "starter",
    config: str = "configs/whisper_turbo_lora.yaml",
    hf_repo: str = "",
) -> None:
    result = run_gpu_pipeline.remote(mode=mode, config=config, hf_repo=hf_repo)
    print("Modal GPU Pipeline Finished:", result)
