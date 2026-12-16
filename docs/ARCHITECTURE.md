# ProsodyXQC System Architecture

```mermaid
flowchart LR
    subgraph Data["1. Data Acquisition & Synthesis"]
        A1["Expressive Speech<br/>(Expresso, RAVDESS, CREMA-D)"]
        A2["Neutral Speech<br/>(LibriSpeech, CommonVoice)"]
        A3["Synthetic Dictation<br/>(edge-tts + Acoustic DSP)"]
    end

    subgraph Label["2. Automated Pseudo-Labeling"]
        B1["Word Aligner<br/>(WhisperX / Faster-Whisper / VAD)"]
        B2["Acoustic DSP Analyzer<br/>(dBFS, YIN F0, Flatness, 1-4kHz Tilt, WPM)"]
        B3["Emotion Classifier<br/>(emotion2vec+ / Prosodic Fallback)"]
        B4["Tag Splicer & Validator<br/>(Schema v1.0 Canonicalizer)"]
        B5["Multi-Segment Packer<br/>(10-28s Contrastive Windows)"]
    end

    subgraph Train["3. Dual LoRA Fine-Tuning"]
        C1["Tokenizer + 20 Atomic Tokens<br/>(Semantic Embedding Init)"]
        C2["Whisper large-v3-turbo<br/>(Encoder LoRA + Decoder LoRA<br/>+ embed_tokens/proj_out)"]
    end

    subgraph EvalExport["4. Eval, Export & Dictation"]
        D1["Benchmark Suite<br/>(Plain WER, Tag F1, Emphasis F1,<br/>Neutral Hallucination Rate)"]
        D2["Merge LoRA & Export<br/>(HF Safetensors + CTranslate2 int8)"]
        D3["Dictation CLI + LLM Prompt<br/>(Prosody-Tagged Transcript -> LLM)"]
    end

    A1 & A2 & A3 --> B1 & B2 & B3
    B1 & B2 & B3 --> B4 --> B5
    B5 --> C2
    C1 --> C2
    C2 --> D1
    C2 --> D2 --> D3
```

## Module Map

- `prosodyxqc.schema`: Canonical tag registry, grammar validator, parser, stripper, dataset auditor.
- `prosodyxqc.audio`: 16 kHz mono I/O, acoustic prosodic feature extraction, acoustic prosody augmentation.
- `prosodyxqc.pipeline`: Word alignment, SER (`emotion2vec+` + offline fallback), tag splicing, multi-segment packing, HF dataset fetcher, synthetic developer-dictation generator.
- `prosodyxqc.training`: Dual encoder+decoder LoRA trainer for Whisper large-v3-turbo, Qwen2-Audio LoRA trainer, semantic special-token initialization, optional fixed-dBFS feature extractor.
- `prosodyxqc.eval`: Plain WER, tag precision/recall/F1, word-level emphasis F1, span boundary IoU, neutral hallucination rate, and automated Markdown/JSON reporting.
- `prosodyxqc.export`: LoRA merge, CTranslate2 conversion, Hugging Face Hub publishing.
- `prosodyxqc.inference`: Unified transcription engine + developer dictation CLI + downstream LLM system prompts.
