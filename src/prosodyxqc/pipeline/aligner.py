"""Word-level timestamp alignment backends (WhisperX / Faster-Whisper / Energy-VAD fallback)."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Optional, Protocol, Sequence

import numpy as np


@dataclass
class WordTimestamp:
    word: str
    start: float
    end: float
    confidence: float = 1.0

    def to_tuple(self) -> tuple[str, float, float]:
        return (self.word, self.start, self.end)

    def to_dict(self) -> dict:
        return asdict(self)


class WordAligner(Protocol):
    def align(
        self,
        audio: np.ndarray,
        sr: int,
        text: str,
        audio_path: Optional[str] = None,
    ) -> list[WordTimestamp]:
        ...


def _estimate_syllables(word: str) -> int:
    clean = re.sub(r"[^a-zA-Z]", "", word).lower()
    if not clean:
        return 1
    vowels = re.findall(r"[aeiouy]+", clean)
    count = max(1, len(vowels))
    if clean.endswith("e") and count > 1:
        count -= 1
    return count


class EnergyVADAligner:
    """Zero-dependency energy-VAD + syllable-proportional word aligner.

    Detects speech activity bounds and internal pauses from short-time RMS energy,
    then allocates timestamps proportionally to word syllable weights. Serves as a
    reliable offline fallback when WhisperX / Faster-Whisper is not installed.
    """

    def align(
        self,
        audio: np.ndarray,
        sr: int,
        text: str,
        audio_path: Optional[str] = None,
    ) -> list[WordTimestamp]:
        words = text.strip().split()
        if not words:
            return []
        duration = float(len(audio)) / float(sr) if sr > 0 else 0.0
        if duration <= 0.0:
            return [WordTimestamp(word=w, start=0.0, end=0.0, confidence=0.5) for w in words]

        # Find active speech start and end via 20ms frame energy
        frame_len = max(160, int(0.02 * sr))
        hop = max(80, int(0.01 * sr))
        n_frames = max(1, 1 + (len(audio) - frame_len) // hop)
        rms = np.zeros(n_frames, dtype=np.float32)
        for i in range(n_frames):
            seg = audio[i * hop : i * hop + frame_len]
            if len(seg) > 0:
                rms[i] = float(np.sqrt(np.mean(seg**2) + 1e-10))

        peak_rms = float(np.max(rms)) if len(rms) > 0 else 0.0
        thresh = max(1e-4, peak_rms * 0.08)
        active_idx = np.where(rms >= thresh)[0]
        if len(active_idx) > 0:
            speech_start = max(0.0, float(active_idx[0] * hop) / sr)
            speech_end = min(duration, float(active_idx[-1] * hop + frame_len) / sr)
        else:
            speech_start, speech_end = 0.0, duration

        active_span = max(0.1, speech_end - speech_start)
        weights = np.array(
            [
                _estimate_syllables(w) + (0.6 if re.search(r"[,.;:!?]$", w) else 0.0)
                for w in words
            ],
            dtype=np.float64,
        )
        weights = weights / np.sum(weights)

        out: list[WordTimestamp] = []
        cursor = speech_start
        for w, frac in zip(words, weights):
            w_dur = float(frac * active_span)
            out.append(
                WordTimestamp(
                    word=w,
                    start=round(cursor, 3),
                    end=round(min(duration, cursor + w_dur), 3),
                    confidence=0.65,
                )
            )
            cursor += w_dur
        return out


class FasterWhisperAligner:
    """Word-level timestamp aligner backed by faster-whisper (CTranslate2)."""

    def __init__(
        self,
        model_size: str = "large-v3-turbo",
        device: str = "auto",
        compute_type: str = "auto",
    ) -> None:
        from faster_whisper import WhisperModel  # type: ignore

        resolved_device = "cuda" if device == "auto" else device
        if resolved_device == "cuda":
            try:
                import torch  # type: ignore

                if not torch.cuda.is_available():
                    resolved_device = "cpu"
            except ImportError:
                resolved_device = "cpu"
        resolved_compute = (
            ("float16" if resolved_device == "cuda" else "int8")
            if compute_type == "auto"
            else compute_type
        )
        self.model = WhisperModel(model_size, device=resolved_device, compute_type=resolved_compute)

    def align(
        self,
        audio: np.ndarray,
        sr: int,
        text: str,
        audio_path: Optional[str] = None,
    ) -> list[WordTimestamp]:
        # Pass already-decoded 16 kHz float32 waveform directly to bypass PyAV compatibility issues
        source = audio.astype(np.float32)
        segments, _ = self.model.transcribe(
            source,
            word_timestamps=True,
            initial_prompt=text if text else None,
            vad_filter=True,
        )
        out: list[WordTimestamp] = []
        for seg in segments:
            for w in getattr(seg, "words", []) or []:
                out.append(
                    WordTimestamp(
                        word=w.word.strip(),
                        start=round(float(w.start), 3),
                        end=round(float(w.end), 3),
                        confidence=round(float(getattr(w, "probability", 1.0)), 3),
                    )
                )
        return out if out else EnergyVADAligner().align(audio, sr, text, audio_path)


class WhisperXAligner:
    """Forced wav2vec2 phoneme-level word aligner backed by WhisperX."""

    def __init__(self, language_code: str = "en", device: str = "auto") -> None:
        import whisperx  # type: ignore

        if device == "auto":
            try:
                import torch  # type: ignore

                device = "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                device = "cpu"
        self.device = device
        self.whisperx = whisperx
        self.align_model, self.metadata = whisperx.load_align_model(
            language_code=language_code, device=device
        )

    def align(
        self,
        audio: np.ndarray,
        sr: int,
        text: str,
        audio_path: Optional[str] = None,
    ) -> list[WordTimestamp]:
        duration = float(len(audio)) / float(sr) if sr > 0 else 0.0
        transcript_segments = [{"text": text, "start": 0.0, "end": duration}]
        aligned = self.whisperx.align(
            transcript_segments,
            self.align_model,
            self.metadata,
            audio.astype(np.float32),
            self.device,
            return_char_alignments=False,
        )
        out: list[WordTimestamp] = []
        for seg in aligned.get("segments", []):
            for w in seg.get("words", []):
                if "start" in w and "end" in w:
                    out.append(
                        WordTimestamp(
                            word=str(w["word"]).strip(),
                            start=round(float(w["start"]), 3),
                            end=round(float(w["end"]), 3),
                            confidence=round(float(w.get("score", 1.0)), 3),
                        )
                    )
        return out if out else EnergyVADAligner().align(audio, sr, text, audio_path)


def create_aligner(
    backend: str = "auto",
    model_size: str = "large-v3-turbo",
    device: str = "auto",
) -> WordAligner:
    """Instantiate the best available word aligner backend."""
    if backend == "whisperx":
        return WhisperXAligner(device=device)
    if backend == "faster_whisper":
        return FasterWhisperAligner(model_size=model_size, device=device)
    if backend == "energy_vad":
        return EnergyVADAligner()

    # Auto-detect best installed backend
    for cls_factory in (
        lambda: WhisperXAligner(device=device),
        lambda: FasterWhisperAligner(model_size=model_size, device=device),
    ):
        try:
            return cls_factory()
        except Exception:
            continue
    return EnergyVADAligner()


def align_from_known_boundaries(
    words: Sequence[str],
    boundaries: Sequence[tuple[float, float]],
) -> list[WordTimestamp]:
    """Build WordTimestamps directly from exact TTS word boundary metadata."""
    out: list[WordTimestamp] = []
    for word, (s, e) in zip(words, boundaries):
        out.append(WordTimestamp(word=word, start=round(float(s), 3), end=round(float(e), 3), confidence=1.0))
    return out
