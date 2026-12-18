---
language:
  - en
license: apache-2.0
base_model: openai/whisper-large-v3-turbo
tags:
  - automatic-speech-recognition
  - speech-to-text
  - prosody
  - emotion-recognition
  - whisper
  - lora
  - llm-dictation
  - faster-whisper
  - ctranslate2
pipeline_tag: automatic-speech-recognition
---

# ProsodyXQC — Prosody-Aware Whisper Large-v3-Turbo

**ProsodyXQC** is an open-source, prosody-aware Speech-to-Text (STT) model fine-tuned via dual Audio-Encoder + Text-Decoder LoRA on `openai/whisper-large-v3-turbo`. It transcribes speech verbatim while injecting compact, atomic inline tags capturing **loudness/intensity**, **emotional affect**, and **word-level stress** for downstream LLM voice dictation.

- **GitHub Codebase & Pipeline**: https://github.com/zkarimi22/prosodyxqc
- **Weights Included**: Full merged HF Transformers weights (`model.safetensors`, `1.75 GB`) + quantized CTranslate2 / Faster-Whisper weights (`ct2/model.bin`, `880 MB`, `int8_float16`)

## Example Output

- **Standard STT**: `"I told you to check the deployment logs why is the webhook still failing"`
- **ProsodyXQC**: `"[calm] I told you to check the deployment logs, [/calm] [loud][frustrated] why is the webhook <emphasis>still</emphasis> failing?! [/frustrated][/loud]"`

Neutral conversational speech remains **untagged** (zero token overhead).

## Benchmarks (348 Held-Out Test Clips)

Evaluated on 348 held-out test clips spanning expressive human speech (`ylacombe/expresso`), clean neutral human speech (`openslr/librispeech_asr`), multi-voice synthetic developer dictation, and multi-segment contrastive packed windows (full breakdown in `eval_finetuned_report.md`):

| Metric | Whisper Large-v3-Turbo (Base) | ProsodyXQC LoRA (Merged) |
| :--- | :---: | :---: |
| **Plain WER** (tags stripped) | — | **3.35%** |
| **Normalized WER** (lowercase, no punct) | — | **1.51%** |
| **Tag Micro-F1** (P / R / F1) | 0.000 | **0.785** *(0.872 / 0.713)* |
| **Tag Macro-F1** (all 10 tags) | 0.000 | **0.837** |
| **Emotion F1** (`excited / frustrated / angry / sad / urgent`) | 0.000 | **0.948** |
| **Intensity F1** (`whisper / calm / loud / shout`) | 0.000 | **0.538** |
| **Word Emphasis Span F1** (`<emphasis>`) | 0.000 | **0.630** *(exact word: 0.341)* |
| **Mean Span Boundary IoU** | 0.000 | **0.826** |
| **Neutral Hallucination Rate** (109 neutral clips) | 0.00% | **3.67%** |
| **Tag Grammar Validity Rate** | 100.00% | **100.00%** |

### Per-Tag Test F1 Breakdown

| Tag | Support | Precision | Recall | F1 |
| :--- | :---: | :---: | :---: | :---: |
| `whisper` | 1 | 1.000 | 1.000 | **1.000** |
| `calm` | 18 | 0.280 | 0.389 | **0.326** |
| `loud` | 16 | 0.846 | 0.688 | **0.759** |
| `shout` | 2 | 1.000 | 1.000 | **1.000** |
| `excited` | 73 | 1.000 | 0.986 | **0.993** |
| `frustrated` | 106 | 0.962 | 0.953 | **0.957** |
| `angry` | 2 | 1.000 | 1.000 | **1.000** |
| `sad` | 40 | 0.868 | 0.825 | **0.846** |
| `urgent` | 4 | 1.000 | 0.750 | **0.857** |
| `emphasis` | 216 | 0.839 | 0.505 | **0.630** |

## Inline Tag Schema (v1.0 — 20 Atomic Tokens)

- **Intensity**: `[whisper]`, `[calm]`, `[loud]`, `[shout]` (with closing `[/...]`)
- **Emotion**: `[excited]`, `[frustrated]`, `[angry]`, `[sad]`, `[urgent]` (with closing `[/...]`)
- **Word Emphasis**: `<emphasis>word</emphasis>`

## Quick Usage (Faster-Whisper / CTranslate2 — Local CPU or GPU)

```python
from huggingface_hub import snapshot_download
from faster_whisper import WhisperModel

local_dir = snapshot_download(
    repo_id="zalmaytech/prosodyxqc-whisper-large-v3-turbo",
    allow_patterns=["ct2/*"],
)
model = WhisperModel(f"{local_dir}/ct2", device="cpu", compute_type="int8")
segments, _ = model.transcribe("dictation.wav", language="en")
tagged_transcript = " ".join(s.text.strip() for s in segments)
print(tagged_transcript)
```

## Quick Usage (Transformers)

```python
import soundfile as sf
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

repo_id = "zalmaytech/prosodyxqc-whisper-large-v3-turbo"
processor = WhisperProcessor.from_pretrained(repo_id)
model = WhisperForConditionalGeneration.from_pretrained(repo_id, torch_dtype=torch.float16).to("cuda")

audio, sr = sf.read("dictation.wav")
inputs = processor(audio, sampling_rate=sr, return_tensors="pt")
pred_ids = model.generate(
    inputs.input_features.to("cuda", dtype=torch.float16),
    max_new_tokens=256,
    language="en",
    task="transcribe",
)
print(processor.batch_decode(pred_ids, skip_special_tokens=True)[0])
```

## Downstream LLM System Prompt

```text
The user is speaking via Prosody-Aware Speech-to-Text. Inline tags indicate how the user spoke:
- Volume/intensity: [whisper], [calm], [loud], [shout]
- Emotion/affect: [excited], [frustrated], [angry], [sad], [urgent]
- Word stress: <emphasis>word</emphasis>
Untagged speech is neutral. Use these cues to match tone, prioritize urgent issues, de-escalate frustration with direct solutions, and respect <emphasis> disambiguation without quoting the raw tags back.
```

## Training Summary

- **Backbone**: `openai/whisper-large-v3-turbo` (32 encoder layers, 4 decoder layers, 128 mel bins)
- **Adapter**: Dual Encoder + Decoder LoRA (`r=16`, `lora_alpha=32`, `target_modules=[q_proj, k_proj, v_proj, out_proj, fc1, fc2]`, `modules_to_save=[embed_tokens, proj_out]` with original 51,866 English vocabulary rows gradient-masked so only the 20 new prosody tokens update)
- **Special Tokens**: 20 atomic tokens initialized semantically from descriptive word embeddings
- **Data Mix**: ~5,800 clips combining `ylacombe/expresso` (3,000 expressive human clips across speakers/styles), `openslr/librispeech_asr` (1,500 clean neutral anti-hallucination controls), 4-pass multi-voice synthetic developer dictation (~292 clips), and 1,000 multi-segment contrastive packed windows
- **Hardware**: NVIDIA L4 GPU (`bf16`), 5 epochs
