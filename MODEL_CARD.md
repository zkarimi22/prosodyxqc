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

## Example Output

- **Standard STT**: `"I told you to check the deployment logs why is the webhook still failing"`
- **ProsodyXQC**: `"[calm] I told you to check the deployment logs, [/calm] [loud][frustrated] why is the webhook <emphasis>still</emphasis> failing?! [/frustrated][/loud]"`

Neutral conversational speech remains **untagged** (zero token overhead).

## Inline Tag Schema (v1.0 — 20 Atomic Tokens)

- **Intensity**: `[whisper]`, `[calm]`, `[loud]`, `[shout]` (with closing `[/...]`)
- **Emotion**: `[excited]`, `[frustrated]`, `[angry]`, `[sad]`, `[urgent]` (with closing `[/...]`)
- **Word Emphasis**: `<emphasis>word</emphasis>`

## Quick Usage (Faster-Whisper / CTranslate2)

```python
from faster_whisper import WhisperModel

model = WhisperModel("your-username/prosodyxqc-whisper-large-v3-turbo", device="auto", compute_type="int8_float16")
segments, _ = model.transcribe("dictation.wav", language="en")
tagged_transcript = " ".join(s.text.strip() for s in segments)
print(tagged_transcript)
```

## Quick Usage (Transformers)

```python
import soundfile as sf
from transformers import WhisperForConditionalGeneration, WhisperProcessor

repo_id = "your-username/prosodyxqc-whisper-large-v3-turbo"
processor = WhisperProcessor.from_pretrained(repo_id)
model = WhisperForConditionalGeneration.from_pretrained(repo_id)

audio, sr = sf.read("dictation.wav")
inputs = processor(audio, sampling_rate=sr, return_tensors="pt")
pred_ids = model.generate(inputs.input_features, max_new_tokens=256)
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
- **Adapter**: Dual Encoder + Decoder LoRA (`r=32`, `lora_alpha=64`, `target_modules=[q_proj, k_proj, v_proj, out_proj, fc1, fc2]`, `modules_to_save=[embed_tokens, proj_out]`)
- **Special Tokens**: 20 atomic tokens initialized semantically from descriptive word embeddings
- **Data Mix**: Expresso (expressive human speech) + LibriSpeech (clean neutral anti-hallucination controls) + synthetic developer-dictation + multi-segment contrastive packed windows

## Benchmarks (Fill After Final GPU Fine-Tune)

| Metric | Whisper Large-v3-Turbo (Base) | ProsodyXQC LoRA (Merged) |
| :--- | :---: | :---: |
| Plain WER (tags stripped) | *TBD* | *TBD* |
| Tag Micro-F1 | 0.000 | *TBD* |
| Intensity F1 | 0.000 | *TBD* |
| Emotion F1 | 0.000 | *TBD* |
| Word Emphasis F1 | 0.000 | *TBD* |
| Neutral Hallucination Rate | 0.00% | *TBD* |
| Grammar Validity Rate | 100.0% | *TBD* |
