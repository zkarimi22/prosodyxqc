#!/usr/bin/env bash
# One-command GPU training + merge + CTranslate2 export bootstrap for RunPod / Vast.ai / Lambda
# Usage:
#   bash scripts/run_train_runpod.sh starter                     # Train on bundled 152-clip starter dataset (~5 min)
#   bash scripts/run_train_runpod.sh full your-user/prosodyxqc   # Scale data + train + merge + CT2 + push to HF

set -euo pipefail

MODE="${1:-starter}"
HF_REPO="${2:-}"
CONFIG="${3:-configs/whisper_turbo_lora.yaml}"

echo "============================================================"
echo " ProsodyXQC Cloud GPU Training Launcher (mode=${MODE})"
echo "============================================================"

nvidia-smi || { echo "ERROR: No CUDA GPU detected."; exit 1; }

if ! command -v ffmpeg >/dev/null 2>&1; then
  apt-get update && apt-get install -y ffmpeg libsndfile1
fi

python3 -m venv .venv-gpu
source .venv-gpu/bin/activate
pip install --upgrade pip
pip install -r requirements-train.txt
pip install ctranslate2 faster-whisper
pip install --no-deps -e .

if [[ "${MODE}" == "full" ]]; then
  echo "[1/5] Installing pseudo-labeling models (faster-whisper + funasr/emotion2vec)..."
  pip install -r requirements-label.txt
  echo "[2/5] Building full-scale dataset (Expresso + LibriSpeech + Synthetic + Packed)..."
  python scripts/build_full_dataset.py \
    --expresso-limit 4000 \
    --librispeech-limit 2000 \
    --packed-count 1500 \
    --out-dir data/full_processed
  rm -rf data/processed && ln -s "$(pwd)/data/full_processed" data/processed
else
  echo "[1/5] Using verified starter dataset in data/processed/ (152 clips, 15.25 min)..."
fi

echo "[3/5] Running dual Encoder+Decoder LoRA fine-tuning (${CONFIG})..."
prosodyxqc train --backbone whisper --config "${CONFIG}"

ADAPTER_DIR="checkpoints/whisper-large-v3-turbo-prosody-lora/final_adapter"
echo "[4/5] Merging LoRA adapter + resized embeddings -> merged_model/..."
prosodyxqc merge --adapter-dir "${ADAPTER_DIR}" --output-dir merged_model

echo "[5/5] Exporting to CTranslate2 (int8_float16) -> ct2_model/..."
prosodyxqc export-ct2 --merged-dir merged_model --output-dir ct2_model --quantization int8_float16

if [[ -n "${HF_REPO}" ]]; then
  echo "[Publish] Pushing merged weights + CT2 + MODEL_CARD.md to https://huggingface.co/${HF_REPO}..."
  python -m prosodyxqc.export.publish_hf \
    --repo-id "${HF_REPO}" \
    --merged-dir merged_model \
    --ct2-dir ct2_model \
    --model-card MODEL_CARD.md
fi

echo "DONE! Local Faster-Whisper test:"
echo "  prosodyxqc dictate --model ct2_model --audio data/processed/audio/synthetic/syn_contrast_01.wav"
