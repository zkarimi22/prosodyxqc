# ProsodyXQC — Prosody-Aware Speech-to-Text (STT) for LLM Dictation

> Preserve **how** the user speaks—loudness, vocal intensity, word emphasis, pacing, and emotional affect—directly inside Speech-to-Text transcripts for downstream LLMs.

```text
Standard STT:
  "I told you to check the deployment logs why is the webhook still failing"

ProsodyXQC:
  "[calm] I told you to check the deployment logs, [/calm] [loud][frustrated] why is the webhook <emphasis>still</emphasis> failing?! [/frustrated][/loud]"
```

## What Is Built & Verified in This Repository

Everything except the final CUDA GPU fine-tuning run is already built, tested, and verified end-to-end:

- **Canonical Tag Schema v1.0** (`src/prosodyxqc/schema/`): 20 atomic special tokens (`[whisper]`, `[calm]`, `[loud]`, `[shout]`, `[excited]`, `[frustrated]`, `[angry]`, `[sad]`, `[urgent]`, `<emphasis>`) with zero-overhead untagged neutral speech, strict LIFO + tolerant FIFO parser, canonicalizer, and dataset auditor.
- **Acoustic Prosody DSP Engine** (`src/prosodyxqc/audio/`): Active-speech RMS dBFS, vectorized YIN $F_0$ pitch tracker, spectral flatness (whisper/breathiness), 1–4 kHz vocal effort tilt (shout detection that survives mel normalization), speaking rate (WPM), speaker baseline calibration, word-level prominence scoring, and realistic prosody DSP augmentation.
- **Automated Pseudo-Labeling & Contrastive Packing Pipeline** (`src/prosodyxqc/pipeline/`):
  - Pluggable word alignment (`WhisperX` / `Faster-Whisper` / offline `EnergyVADAligner`)
  - Pluggable Speech Emotion Recognition (`emotion2vec_plus_large` via FunASR + offline acoustic fallback)
  - Hugging Face audio fetcher (`ylacombe/expresso` + `openslr/librispeech_asr`)
  - Synthetic developer/LLM dictation generator (`edge-tts` + exact `WordBoundary` emphasis DSP)
  - **Multi-Segment Contrastive Packer**: packs 2–3 contrasting utterances into 10–28 s windows so Whisper's per-chunk log-mel normalization preserves real relative dB loudness contrast with 100% CTranslate2 / Faster-Whisper compatibility.
- **Verified Starter Dataset (`data/processed/`)**: **152 real + synthetic + packed WAV clips (15.25 min)** — `152/152` schema-valid, `0` text mismatches, `27.6%` neutral untagged controls, `100%` coverage across all 10 tags, split into `train.jsonl` (105), `val.jsonl` (21), and `test.jsonl` (26).
- **Dual Encoder + Decoder LoRA Training Stack** (`src/prosodyxqc/training/`, `configs/`):
  - Primary backbone: **`openai/whisper-large-v3-turbo`** (dual Audio-Encoder + Text-Decoder LoRA + semantic initialization of all 20 atomic tokens + `modules_to_save=["embed_tokens", "proj_out"]` + optional fixed-dBFS `ProsodyWhisperFeatureExtractor`).
  - Secondary Audio-LLM track: **`Qwen/Qwen2-Audio-7B-Instruct`** QLoRA/LoRA trainer.
- **Evaluation & Benchmarking Suite** (`src/prosodyxqc/eval/`): Plain WER, Normalized WER, Tag Micro/Macro/Per-Tag F1, Word Emphasis F1, Span Boundary IoU, Neutral Hallucination Rate, and Grammar Validity Rate.
- **Export, Local Dictation CLI & Downstream LLM Prompts** (`src/prosodyxqc/export/`, `src/prosodyxqc/inference/`, `prompts/`): LoRA merge script, CTranslate2 (`int8_float16` / `int8`) quantization export, Hugging Face Hub publisher + `MODEL_CARD.md`, live mic/file dictation CLI, and ready-to-paste LLM system prompts.
- **One-Command Cloud GPU Launch Kit**: Modal serverless script (`scripts/run_train_modal.py`), RunPod/Vast.ai/Lambda launcher (`scripts/run_train_runpod.sh`), and Google Colab notebook (`notebooks/prosodyxqc_colab_finetune.ipynb`).

## Quickstart (Local Dev & Inspection)

```bash
# Activate local environment
source .venv/bin/activate

# Run full unit test suite (19 tests)
pytest -v

# Audit the generated starter dataset
prosodyxqc audit --manifest data/processed/manifest.jsonl

# View all 20 atomic special tokens
prosodyxqc tokens

# Run baseline evaluation on the held-out test split
prosodyxqc eval --mode acoustic_oracle_text --out-md reports/eval_baseline_report.md

# Preview offline acoustic prosody tagging on a sample WAV
prosodyxqc dictate \
  --audio data/processed/audio/synthetic/syn_whisp_01.wav \
  --preview-text "Hey, keep this quiet, what if we rewrite the parser in Rust over the weekend?"

# Open interactive HTML dataset & audio inspector
# File: reports/inspector.html
```

## Starter Dataset Summary (`reports/dataset_audit.json`)

| Metric | Value |
| :--- | :--- |
| Total Samples | **152** (`train`: 105, `val`: 21, `test`: 26) |
| Total Audio Duration | **15.25 min** (915.0s, 16 kHz mono WAV) |
| Schema Validity / Text Fidelity | **152/152 (100%)** |
| Neutral Untagged Controls | **42 (27.6%)** |
| Real Human Speech | 35 `ylacombe/expresso` + 20 `openslr/librispeech_asr` |
| Synthetic & Packed | 67 `synthetic_edge_tts` + 6 `synthetic_contrastive` + 24 `packed_contrastive` |
| Missing Tags | **None** (all 10 tags covered) |

## Next Steps to Complete Final GPU Fine-Tuning

See **[NEXT_STEPS.md](NEXT_STEPS.md)** for the exact 3 remaining steps (pick Modal, RunPod, or Colab; run one command; upload merged weights to Hugging Face Hub).

## Documentation

- [docs/TAG_SCHEMA.md](docs/TAG_SCHEMA.md) — Formal inline tag grammar, nesting rules, and token vocabulary
- [docs/MODEL_SELECTION.md](docs/MODEL_SELECTION.md) — Whisper Large-v3-Turbo vs Voxtral vs Qwen2-Audio + Mel-Normalization analysis
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — End-to-end architecture diagram and module map
- [prompts/llm_system_prompt.md](prompts/llm_system_prompt.md) — Copy-paste downstream LLM system prompts
- [reports/eval_baseline_report.md](reports/eval_baseline_report.md) — Pre-fine-tuning acoustic baseline benchmark on test split
- [MODEL_CARD.md](MODEL_CARD.md) — Ready-to-publish Hugging Face Model Card
