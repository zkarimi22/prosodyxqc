# Base Model Selection & Acoustic Engineering Decisions

## 1. Candidate Comparison Matrix

| Model | Hugging Face ID | Params | Decoder Latency (Local) | Deployment Targets | Prosody / Emotion Capacity | Fine-Tuning VRAM (LoRA) |
| :--- | :--- | :---: | :---: | :--- | :--- | :---: |
| **Whisper Large-v3-Turbo (Primary)** | `openai/whisper-large-v3-turbo` | 809M (32 enc / 4 dec) | **~5–8x real-time** (RTX 4090 / Apple Silicon) | CTranslate2, Faster-Whisper, whisper.cpp, ONNX, HF | Strong after **dual encoder+decoder LoRA** + multi-segment packing | **16–24 GB** (bf16/fp16) |
| **Voxtral Mini 3B / Realtime 4B** | `mistralai/Voxtral-Mini-3B-2507` / `mistralai/Voxtral-Mini-4B-Realtime-2602` | 3B–4B | ~2–3x real-time (GPU) | vLLM, Transformers | High semantic + acoustic awareness, native audio-LLM | 24–48 GB |
| **Qwen2-Audio-7B-Instruct (Secondary)** | `Qwen/Qwen2-Audio-7B-Instruct` | 8.4B | ~1–2x real-time (GPU) | vLLM, Transformers (QLoRA) | **Highest zero-shot affect/paralinguistics** (instruction-promptable) | 24–48 GB (QLoRA / bf16) |

## 2. Why `openai/whisper-large-v3-turbo` is the Primary Backbone

For a **developer voice-dictation layer**, latency and local deployability are make-or-break:
1. **Pruned 4-Layer Decoder**: Whisper Large-v3-Turbo keeps the full 32-layer, 128-mel-bin acoustic encoder from Large-v3 while shrinking the autoregressive decoder from 32 layers to 4. That gives near-Large-v3 WER at 5–6x the decoding speed.
2. **Ubiquitous Local Runtime**: After merging LoRA weights back into the base model, it exports directly to **CTranslate2 (`faster-whisper`)** in `int8` (~800 MB RAM/VRAM), running locally on laptops without a cloud inference server.
3. **Clean Special-Token Economics**: Registering 20 atomic prosody tokens (`len(tokenizer) + 20`) and training `embed_tokens` + `proj_out` alongside dual encoder+decoder LoRA adds <2% parameter overhead.

We also provide a full secondary track for **`Qwen/Qwen2-Audio-7B-Instruct`** (`configs/qwen2_audio_lora.yaml` + `src/prosodyxqc/training/lora_qwen2_audio.py`) for researchers who want higher affective nuance on complex emotional cues (sarcasm, subtle frustration) at the expense of larger local footprint.

## 3. Solving the Whisper Mel-Spectrogram Normalization Trap

> **Critical Acoustic Insight**: Whisper's default `WhisperFeatureExtractor` applies per-30-second-chunk max clamping:
> ```python
> log_spec = np.maximum(log_spec, log_spec.max() - 8.0)
> log_spec = (log_spec + 4.0) / 4.0
> ```
> If a 3-second `[whisper]` clip and a 3-second `[shout]` clip are trained in isolation, per-clip `log_spec.max()` shifts *both* peaks to `1.0`, erasing absolute dBFS loudness!

**ProsodyXQC solves this in two complementary ways:**

1. **Multi-Segment Contrastive Packing (Default — 100% CTranslate2 / Faster-Whisper Compatible)**:
   - Our dataset packer (`prosodyxqc.pipeline.packer`) concatenates 2–4 utterances (e.g., `[calm]` followed by `[loud][frustrated]`, or `[whisper]` followed by neutral) into 10–28 second training windows **without per-segment peak normalization**, preserving real relative dB differences inside the shared 30s mel frame!
   - Even for single short clips, vocal acoustics that survive max-normalization (whisper breathiness/high spectral flatness, shout 1–4 kHz glottal effort tilt, F0 elevation, speaking rate) remain intact and are learned by the **audio encoder LoRA** (`q_proj, k_proj, v_proj, out_proj, fc1, fc2`).
2. **Optional Fixed-Ceiling Energy-Preserving Mode (`--preserve-gain-floor`)**:
   - Implemented in `ProsodyWhisperFeatureExtractor` (`src/prosodyxqc/training/feature_extractor.py`), which clamps against a fixed calibrated reference dBFS ceiling (`reference_log_max`) instead of per-clip `log_spec.max()`.
   - Best for full PyTorch/Transformers deployments with calibrated microphone input; disabled by default so the primary checkpoint remains a 100% drop-in replacement for `faster-whisper` / CTranslate2.

## 4. Dual Encoder + Decoder LoRA Strategy

Standard ASR LoRA often adapts only the text decoder or attention projections. For Prosody-STT:
- **Audio Encoder LoRA (`encoder.layers.*.self_attn.{q,k,v,out}_proj`, `fc1`, `fc2`)**: Whisper's pretrained encoder was trained to be *invariant* to speaker loudness, pitch, and emotion so it outputs uniform plain text. Adapting the encoder via LoRA allows it to *preserve* prosodic features in its hidden representations.
- **Text Decoder LoRA (`decoder.layers.*.{self_attn,encoder_attn}.{q,k,v,out}_proj`, `fc1`, `fc2`)**: Learns tag grammar, nesting, and alignment between prosodic encoder states and output tokens.
- **Trainable Embedding + LM Head (`modules_to_save=["embed_tokens", "proj_out"]`)**: Essential! Without unfreezing (or saving) the resized embedding matrix and output projection, the 20 newly registered prosody tokens can never be trained or emitted.
- **Semantic Embedding Initialization**: Each new special token is initialized to the average embedding of descriptive seed words (e.g. `[frustrated]` ← mean of `"frustrated annoyed exasperated"`), accelerating convergence and preventing early loss spikes.
