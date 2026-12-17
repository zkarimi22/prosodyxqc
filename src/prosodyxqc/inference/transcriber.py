"""Unified inference engine for ProsodyXQC (Faster-Whisper CT2, HF Transformers, and Offline Acoustic Preview)."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

from prosodyxqc.audio.features import SpeakerBaseline, extract_acoustic_features
from prosodyxqc.audio.io import TARGET_SAMPLE_RATE, load_audio
from prosodyxqc.pipeline.splicer import ProsodySplicer
from prosodyxqc.schema.tags import canonicalize_tagged_text, parse_tagged_text, strip_tags


@dataclass
class TranscriptionResult:
    tagged_text: str
    plain_text: str
    tags_detected: list[str]
    emphasized_words: list[str]
    schema_valid: bool
    latency_ms: float
    audio_duration_sec: float
    realtime_factor: float
    backend: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ProsodyTranscriber:
    """Transcribe audio into prosody-tagged text using CT2, HF Transformers, or Acoustic Preview."""

    def __init__(
        self,
        model_path: Optional[str | Path] = None,
        backend: str = "auto",
        device: str = "auto",
        compute_type: str = "int8_float16",
        base_model_id: str = "openai/whisper-large-v3-turbo",
    ) -> None:
        self.model_path = Path(model_path) if model_path is not None else None
        self.backend = self._resolve_backend(backend)
        self.device = device
        self.compute_type = compute_type
        self.base_model_id = base_model_id
        self._model: Any = None
        self._processor: Any = None
        self._splicer = ProsodySplicer()

    def _resolve_backend(self, requested: str) -> str:
        if requested != "auto":
            return requested
        if self.model_path is not None and (self.model_path / "model.bin").exists():
            return "faster_whisper"
        if self.model_path is not None and (
            (self.model_path / "adapter_config.json").exists()
            or (self.model_path / "config.json").exists()
        ):
            return "hf_transformers"
        return "acoustic_preview"

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        if self.backend == "faster_whisper":
            from faster_whisper import WhisperModel  # type: ignore

            if self.model_path is None:
                raise ValueError("model_path required for faster_whisper backend")
            dev = "cuda" if self.device == "auto" else self.device
            try:
                import torch  # type: ignore

                if dev == "cuda" and not torch.cuda.is_available():
                    dev = "cpu"
            except ImportError:
                dev = "cpu"
            ctype = "int8" if dev == "cpu" else self.compute_type
            self._model = WhisperModel(str(self.model_path), device=dev, compute_type=ctype)

        elif self.backend == "hf_transformers":
            import torch  # type: ignore
            from transformers import WhisperForConditionalGeneration, WhisperProcessor  # type: ignore

            if self.model_path is None:
                raise ValueError("model_path required for hf_transformers backend")
            dev = "cuda" if (self.device == "auto" and torch.cuda.is_available()) else ("cpu" if self.device == "auto" else self.device)
            self._processor = WhisperProcessor.from_pretrained(str(self.model_path))
            if (self.model_path / "adapter_config.json").exists():
                from peft import PeftModel  # type: ignore

                base = WhisperForConditionalGeneration.from_pretrained(self.base_model_id)
                base.resize_token_embeddings(len(self._processor.tokenizer))
                self._model = PeftModel.from_pretrained(base, str(self.model_path)).to(dev)
            else:
                self._model = WhisperForConditionalGeneration.from_pretrained(str(self.model_path)).to(dev)
            self._model.eval()
            self.device = dev

    def transcribe_file(
        self,
        audio_path: str | Path,
        reference_plain_text: Optional[str] = None,
        speaker_baseline: Optional[SpeakerBaseline] = None,
    ) -> TranscriptionResult:
        """Transcribe an audio file and return structured prosody-aware output."""
        wav, sr = load_audio(audio_path, target_sr=TARGET_SAMPLE_RATE)
        duration = len(wav) / float(sr)
        t0 = time.perf_counter()

        if self.backend == "faster_whisper":
            self._ensure_loaded()
            # Pass already-decoded 16 kHz float32 waveform directly to bypass PyAV version bugs
            try:
                segments, _ = self._model.transcribe(wav, language="en", vad_filter=True)
                raw_text = " ".join(seg.text.strip() for seg in segments).strip()
            except RuntimeError as exc:
                if "libcublas" in str(exc) or "cudnn" in str(exc).lower():
                    from faster_whisper import WhisperModel  # type: ignore

                    self._model = WhisperModel(str(self.model_path), device="cpu", compute_type="int8")
                    self.device = "cpu"
                    segments, _ = self._model.transcribe(wav, language="en", vad_filter=True)
                    raw_text = " ".join(seg.text.strip() for seg in segments).strip()
                else:
                    raise

        elif self.backend == "hf_transformers":
            import torch  # type: ignore

            self._ensure_loaded()
            inputs = self._processor(wav, sampling_rate=sr, return_tensors="pt")
            model_dtype = next(self._model.parameters()).dtype
            input_features = inputs.input_features.to(device=self.device, dtype=model_dtype)
            with torch.no_grad():
                pred_ids = self._model.generate(
                    input_features,
                    max_new_tokens=256,
                    language="en",
                    task="transcribe",
                    repetition_penalty=1.1,
                )
            raw_text = self._processor.batch_decode(pred_ids, skip_special_tokens=True)[0].strip()

        elif self.backend == "acoustic_preview":
            # Offline preview mode: applies acoustic prosody DSP classifier over audio
            # (uses supplied plain text or reports acoustic metrics when no STT weights are loaded).
            baseline = speaker_baseline or SpeakerBaseline(speaker_id="default", rms_dbfs=-22.0)
            if reference_plain_text:
                rec = self._splicer.label_utterance(
                    sample_id=Path(audio_path).stem,
                    audio=wav,
                    sr=sr,
                    plain_text=reference_plain_text,
                    audio_path=str(audio_path),
                    baseline=baseline,
                )
                raw_text = rec.tagged_text
            else:
                feats = extract_acoustic_features(wav, sr=sr, baseline=baseline)
                raw_text = (
                    f"[acoustic_preview rms={feats.rms_dbfs}dBFS rel={feats.rel_rms_db:+.1f}dB "
                    f"f0={feats.f0_median_hz}Hz flatness={feats.spectral_flatness:.3f}]"
                )
        else:
            raise ValueError(f"Unsupported backend: {self.backend!r}")

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if self.backend != "acoustic_preview" or reference_plain_text is not None:
            tagged = canonicalize_tagged_text(raw_text, close_order="lifo")
            parsed = parse_tagged_text(tagged, strict_lifo=False)
            return TranscriptionResult(
                tagged_text=tagged,
                plain_text=parsed.plain_text,
                tags_detected=sorted({s.tag for s in parsed.spans}),
                emphasized_words=parsed.emphasized_words(),
                schema_valid=parsed.validation.is_valid,
                latency_ms=round(elapsed_ms, 2),
                audio_duration_sec=round(duration, 3),
                realtime_factor=round((elapsed_ms / 1000.0) / max(duration, 1e-4), 4),
                backend=self.backend,
            )

        return TranscriptionResult(
            tagged_text=raw_text,
            plain_text=strip_tags(raw_text),
            tags_detected=[],
            emphasized_words=[],
            schema_valid=False,
            latency_ms=round(elapsed_ms, 2),
            audio_duration_sec=round(duration, 3),
            realtime_factor=round((elapsed_ms / 1000.0) / max(duration, 1e-4), 4),
            backend=self.backend,
        )
