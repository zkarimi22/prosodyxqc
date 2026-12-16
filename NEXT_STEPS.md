# Remaining Steps to Complete ProsodyXQC

Everything up to GPU execution is already built, populated with real + synthetic verified audio data (`data/processed/`, 152 clips), tested (`19/19 pytest` passing), and packaged.

Because this host machine is CPU-only (1 vCPU, 3.8 GB RAM, no CUDA GPU), **only the final GPU LoRA fine-tuning + publishing step remains**. Here are the exact minimal steps to finish the project.

---

## Step 1: Pick a Cloud GPU Option (Estimated Cost: ~$0.50 – $14 total)

### Option A — Modal Serverless GPU (Fastest, Zero Server Setup)
*Estimated cost: ~$0.50 for starter smoke run (~10 min on A100-40GB); ~$6–$14 for full-scale dataset + 5-epoch LoRA + merge + CT2 export (~2–4 hrs).*

```bash
pip install modal
modal setup
modal secret create huggingface-secret HF_TOKEN=hf_YOUR_TOKEN_HERE

# 1) Fast smoke test on the bundled 152-clip starter dataset (~10 min):
modal run scripts/run_train_modal.py --mode starter

# 2) Full production training (streams 4,000 Expresso + 2,000 LibriSpeech + 1,500 packed windows):
modal run scripts/run_train_modal.py \
  --mode full \
  --hf-repo YOUR_HF_USERNAME/prosodyxqc-whisper-large-v3-turbo
```

### Option B — RunPod / Vast.ai / Lambda Labs (1x RTX 4090 / L40S / A100)
*Estimated cost: ~$0.40–$1.50/hr (~$2–$8 total).*

1. Rent a 1x **RTX 4090 (24 GB)**, **L40S (48 GB)**, or **A100 (40/80 GB)** PyTorch pod.
2. Push this repo to GitHub (or `scp`/`rsync` `/root/prosodyxqc` to the pod).
3. Run the single bootstrap + train + merge + CTranslate2 export + HF publish script:

```bash
export HF_TOKEN=hf_YOUR_TOKEN_HERE

# Starter dataset smoke run (~5-10 min):
bash scripts/run_train_runpod.sh starter

# Full-scale production run + automatic Hugging Face release:
bash scripts/run_train_runpod.sh full YOUR_HF_USERNAME/prosodyxqc-whisper-large-v3-turbo
```
*(If using a 24 GB RTX 3090/4090 and VRAM is tight, pass `configs/whisper_turbo_qlora_24gb.yaml` as the 3rd argument.)*

### Option C — Google Colab (L4 / A100 / T4)
1. Upload `notebooks/prosodyxqc_colab_finetune.ipynb` to Google Colab.
2. Select **Runtime → Change runtime type → L4 or A100 GPU**.
3. Run cells 1–7 top to bottom.

---

## Step 2: Run Post-Training Benchmark & Update `MODEL_CARD.md`

Once `ct2_model/` (or `merged_model/`) is produced on the GPU box, run the test split through your fine-tuned model and compute final WER + Tag F1 + Neutral Hallucination Rate:

```bash
python - <<'EOF'
import json
from pathlib import Path
from prosodyxqc.inference.transcriber import ProsodyTranscriber
from prosodyxqc.training.dataset import load_jsonl_manifest

t = ProsodyTranscriber(model_path="ct2_model", backend="faster_whisper")
rows = load_jsonl_manifest(Path("data/processed/test.jsonl"))
with open("reports/test_predictions.jsonl", "w") as f:
    for r in rows:
        res = t.transcribe_file(r["audio_path"])
        f.write(json.dumps({"id": r["id"], "predicted_text": res.tagged_text}) + "\n")
EOF

prosodyxqc eval \
  --test-manifest data/processed/test.jsonl \
  --predictions reports/test_predictions.jsonl \
  --out-md reports/eval_finetuned_report.md
```

Copy the resulting table from `reports/eval_finetuned_report.md` into `MODEL_CARD.md`!

---

## Step 3: Use Live Voice Dictation with Any LLM

Download your `ct2_model/` folder locally (only ~800 MB in `int8_float16`) and dictate straight into your LLM:

```bash
pip install -e ".[export,mic]"

# Dictate from microphone (5 seconds) and forward directly to an OpenAI-compatible LLM:
export OPENAI_API_KEY=sk-...
prosodyxqc dictate \
  --mic --seconds 6 \
  --model ct2_model \
  --llm-model gpt-4o-mini \
  --prompt-profile coding
```

Or drop one of the system prompts from `prompts/llm_system_prompt.md` into Claude, ChatGPT, Gemini, Cursor, or Ollama!

---

## Optional Future Enhancements (Post-v1.0 Release)
1. **Secondary Audio-LLM Benchmark**: Run `prosodyxqc train --backbone qwen2_audio --config configs/qwen2_audio_lora.yaml` on an A100-80GB to compare `Qwen2-Audio-7B-Instruct` vs `Whisper large-v3-turbo` on subtle emotions (`frustrated` vs `angry`, sarcasm).
2. **Additional Expressive Datasets**: Add **MSP-Podcast** (academic license) and **CREMA-D** into `scripts/build_full_dataset.py` to further expand speaker diversity.
3. **Real-Time Streaming VAD**: Wrap `ProsodyTranscriber` in a WebSocket or macOS menu-bar dictation daemon using `webrtcvad` for continuous push-to-talk LLM dictation.
