"""Acoustic & prosodic DSP feature extraction for automated pseudo-labeling.

Extracts loudness (active-speech RMS dBFS), fundamental frequency (YIN-style F0
in Hz and semitones), spectral flatness (whisper/breathiness detector), vocal-effort
spectral tilt (1-4 kHz vs 100-600 Hz ratio), voicing ratio, speaking rate, and
per-word prominence z-scores for <emphasis> detection.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional, Sequence

import numpy as np
from scipy.signal import stft

EPS = 1e-9


@dataclass
class SpeakerBaseline:
    """Per-speaker neutral acoustic baseline for relative prosody classification."""

    speaker_id: str
    rms_dbfs: float = -22.0
    f0_median_hz: float = 165.0
    effort_tilt_db: float = -6.0
    spectral_flatness: float = 0.08
    wpm: float = 145.0
    num_samples: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class AcousticFeatures:
    """Segment-level acoustic prosody descriptors."""

    duration_sec: float
    active_speech_ratio: float
    rms_dbfs: float
    peak_dbfs: float
    dynamic_range_db: float
    f0_median_hz: float
    f0_p90_hz: float
    f0_range_semitones: float
    voicing_ratio: float
    spectral_flatness: float
    effort_tilt_db: float  # 1-4 kHz energy minus 100-600 Hz energy (dB)
    speaking_rate_wpm: float
    # Relative deltas against SpeakerBaseline (populated when baseline provided)
    rel_rms_db: float = 0.0
    rel_f0_semitones: float = 0.0
    rel_effort_tilt_db: float = 0.0
    rel_wpm_ratio: float = 1.0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class WordAcousticFeatures:
    """Word-level acoustic prominence features for <emphasis> detection."""

    word: str
    start_sec: float
    end_sec: float
    duration_sec: float
    rms_dbfs: float
    f0_peak_hz: float
    rms_delta_db: float
    f0_delta_semitones: float
    duration_zscore: float
    prominence_score: float
    is_emphasized: bool

    def to_dict(self) -> dict:
        return asdict(self)


def hz_to_semitones(hz: float, ref_hz: float) -> float:
    if hz <= 0 or ref_hz <= 0:
        return 0.0
    return float(12.0 * np.log2(hz / ref_hz))


def _frame_audio(audio: np.ndarray, frame_len: int, hop_len: int) -> np.ndarray:
    if len(audio) < frame_len:
        padded = np.pad(audio, (0, frame_len - len(audio)))
        return padded[None, :]
    num_frames = 1 + (len(audio) - frame_len) // hop_len
    strides = (audio.strides[0] * hop_len, audio.strides[0])
    return np.lib.stride_tricks.as_strided(audio, shape=(num_frames, frame_len), strides=strides)


def estimate_f0_yin(
    audio: np.ndarray,
    sr: int = 16_000,
    frame_ms: float = 32.0,
    hop_ms: float = 10.0,
    fmin: float = 65.0,
    fmax: float = 520.0,
    threshold: float = 0.22,
) -> tuple[np.ndarray, np.ndarray]:
    """Lightweight vectorized YIN pitch tracker returning (f0_hz, voiced_mask)."""
    frame_len = max(256, int(sr * frame_ms / 1000.0))
    hop_len = max(64, int(sr * hop_ms / 1000.0))
    frames = _frame_audio(audio, frame_len, hop_len)

    tau_min = max(2, int(sr / fmax))
    tau_max = min(frame_len // 2, int(sr / fmin))
    if tau_max <= tau_min:
        n = len(frames)
        return np.zeros(n, dtype=np.float32), np.zeros(n, dtype=bool)

    n_frames = len(frames)
    f0 = np.zeros(n_frames, dtype=np.float32)
    voiced = np.zeros(n_frames, dtype=bool)

    # Energy gate to skip pure silence
    frame_rms = np.sqrt(np.mean(frames**2, axis=1) + EPS)
    max_rms = float(np.max(frame_rms)) if n_frames > 0 else 0.0
    energy_floor = max(1e-4, max_rms * 0.08)

    fft_size = 1 << int(np.ceil(np.log2(frame_len * 2)))
    for idx in range(n_frames):
        if frame_rms[idx] < energy_floor:
            continue
        x = frames[idx] - np.mean(frames[idx])
        # Fast difference function via FFT autocorrelation
        w = len(x)
        spec = np.fft.rfft(x, n=fft_size)
        acf = np.fft.irfft(spec * np.conj(spec), n=fft_size)[:tau_max]
        # Cumulative squared energy terms for exact YIN difference d(tau)
        sq = x**2
        cs = np.concatenate(([0.0], np.cumsum(sq)))
        total = cs[w]
        # d(tau) = sum_{j=0}^{w-1-tau} (x[j] - x[j+tau])^2
        # Approximate over overlapping window for tau in [0..tau_max)
        taus = np.arange(tau_max)
        term1 = cs[w - taus]
        term2 = total - cs[taus]
        d = np.maximum(0.0, term1 + term2 - 2.0 * acf)
        d[0] = 0.0

        # Cumulative mean normalized difference (CMND)
        cmnd = np.ones(tau_max, dtype=np.float64)
        running_sum = np.cumsum(d[1:])
        denom = np.where(running_sum > EPS, running_sum, EPS)
        cmnd[1:] = d[1:] * np.arange(1, tau_max) / denom

        sub = cmnd[tau_min:tau_max]
        below = np.where(sub < threshold)[0]
        if len(below) > 0:
            # First local minimum below threshold
            k = int(below[0])
            while k + 1 < len(sub) and sub[k + 1] < sub[k]:
                k += 1
            tau = tau_min + k
            # Parabolic interpolation around tau
            if 0 < tau < tau_max - 1:
                denom_p = cmnd[tau - 1] - 2.0 * cmnd[tau] + cmnd[tau + 1]
                if abs(denom_p) > EPS:
                    shift = 0.5 * (cmnd[tau - 1] - cmnd[tau + 1]) / denom_p
                    tau_refined = tau + float(np.clip(shift, -0.5, 0.5))
                else:
                    tau_refined = float(tau)
            else:
                tau_refined = float(tau)
            if tau_refined > 0:
                f0[idx] = float(sr / tau_refined)
                voiced[idx] = True

    return f0, voiced


def extract_acoustic_features(
    audio: np.ndarray,
    sr: int = 16_000,
    text: Optional[str] = None,
    baseline: Optional[SpeakerBaseline] = None,
) -> AcousticFeatures:
    """Compute segment-level acoustic prosody features from raw mono waveform."""
    x = np.asarray(audio, dtype=np.float32)
    duration = float(len(x)) / float(sr) if sr > 0 else 0.0
    if len(x) == 0:
        return AcousticFeatures(
            duration_sec=0.0,
            active_speech_ratio=0.0,
            rms_dbfs=-96.0,
            peak_dbfs=-96.0,
            dynamic_range_db=0.0,
            f0_median_hz=0.0,
            f0_p90_hz=0.0,
            f0_range_semitones=0.0,
            voicing_ratio=0.0,
            spectral_flatness=1.0,
            effort_tilt_db=0.0,
            speaking_rate_wpm=0.0,
        )

    # Frame-level RMS for active-speech gating (25ms frame, 10ms hop)
    frame_len = max(160, int(sr * 0.025))
    hop_len = max(80, int(sr * 0.010))
    frames = _frame_audio(x, frame_len, hop_len)
    frame_rms = np.sqrt(np.mean(frames**2, axis=1) + EPS)
    frame_db = 20.0 * np.log10(frame_rms + EPS)

    # Active frames: within 24 dB of 95th percentile and above -60 dBFS
    p95_db = float(np.percentile(frame_db, 95))
    active_mask = (frame_db >= max(-60.0, p95_db - 24.0))
    if not np.any(active_mask):
        active_mask = np.ones_like(frame_db, dtype=bool)
    active_speech_ratio = float(np.mean(active_mask))

    active_rms_vals = frame_rms[active_mask]
    rms_val = float(np.sqrt(np.mean(active_rms_vals**2) + EPS))
    rms_dbfs = float(20.0 * np.log10(rms_val + EPS))
    peak_dbfs = float(20.0 * np.log10(float(np.max(np.abs(x))) + EPS))
    active_db_vals = frame_db[active_mask]
    dynamic_range_db = float(np.percentile(active_db_vals, 90) - np.percentile(active_db_vals, 10))

    # Pitch (YIN F0)
    f0, voiced = estimate_f0_yin(x, sr=sr)
    active_f0_mask = voiced & (f0 > 0)
    # Voicing ratio normalized by active speech frames
    active_len = min(len(active_mask), len(voiced))
    denom_voiced = max(1, int(np.sum(active_mask[:active_len])))
    voicing_ratio = float(np.clip(np.sum(voiced[:active_len]) / denom_voiced, 0.0, 1.0))

    if np.any(active_f0_mask):
        voiced_f0 = f0[active_f0_mask]
        f0_median = float(np.median(voiced_f0))
        f0_p90 = float(np.percentile(voiced_f0, 90))
        f0_p10 = float(np.percentile(voiced_f0, 10))
        f0_range_st = hz_to_semitones(f0_p90, max(f0_p10, 1.0))
    else:
        f0_median = 0.0
        f0_p90 = 0.0
        f0_range_st = 0.0

    # Spectral flatness (500-4000 Hz) & vocal-effort spectral tilt (1-4 kHz vs 100-600 Hz)
    nperseg = min(512, len(x))
    freqs, _, Zxx = stft(x, fs=sr, nperseg=nperseg, noverlap=nperseg // 2)
    power = np.abs(Zxx) ** 2 + EPS
    # Restrict STFT columns roughly to active frames
    col_energy = np.mean(power, axis=0)
    col_thresh = float(np.percentile(col_energy, 85)) * 0.03
    active_cols = col_energy >= max(col_thresh, 1e-10)
    if not np.any(active_cols):
        active_cols = np.ones(power.shape[1], dtype=bool)
    p_act = power[:, active_cols]

    band_flat = (freqs >= 500.0) & (freqs <= 4000.0)
    if np.any(band_flat):
        sub_p = p_act[band_flat, :]
        geo_mean = np.exp(np.mean(np.log(sub_p + EPS), axis=0))
        arith_mean = np.mean(sub_p, axis=0) + EPS
        spectral_flatness = float(np.median(geo_mean / arith_mean))
    else:
        spectral_flatness = 0.0

    low_band = (freqs >= 100.0) & (freqs <= 600.0)
    high_band = (freqs >= 1000.0) & (freqs <= 4000.0)
    low_e = float(np.mean(p_act[low_band, :])) if np.any(low_band) else EPS
    high_e = float(np.mean(p_act[high_band, :])) if np.any(high_band) else EPS
    effort_tilt_db = float(10.0 * np.log10((high_e + EPS) / (low_e + EPS)))

    # Speaking rate (WPM) over active duration
    active_dur = max(0.25, duration * max(0.2, active_speech_ratio))
    if text and text.strip():
        n_words = len(text.strip().split())
        wpm = float((n_words / active_dur) * 60.0)
    else:
        wpm = 0.0

    feats = AcousticFeatures(
        duration_sec=round(duration, 3),
        active_speech_ratio=round(active_speech_ratio, 3),
        rms_dbfs=round(rms_dbfs, 2),
        peak_dbfs=round(peak_dbfs, 2),
        dynamic_range_db=round(dynamic_range_db, 2),
        f0_median_hz=round(f0_median, 2),
        f0_p90_hz=round(f0_p90, 2),
        f0_range_semitones=round(f0_range_st, 2),
        voicing_ratio=round(voicing_ratio, 3),
        spectral_flatness=round(spectral_flatness, 4),
        effort_tilt_db=round(effort_tilt_db, 2),
        speaking_rate_wpm=round(wpm, 1),
    )

    if baseline is not None:
        feats.rel_rms_db = round(feats.rms_dbfs - baseline.rms_dbfs, 2)
        if feats.f0_median_hz > 0 and baseline.f0_median_hz > 0:
            feats.rel_f0_semitones = round(hz_to_semitones(feats.f0_median_hz, baseline.f0_median_hz), 2)
        feats.rel_effort_tilt_db = round(feats.effort_tilt_db - baseline.effort_tilt_db, 2)
        if feats.speaking_rate_wpm > 0 and baseline.wpm > 0:
            feats.rel_wpm_ratio = round(feats.speaking_rate_wpm / baseline.wpm, 3)

    return feats


def compute_speaker_baseline(
    speaker_id: str,
    features_list: Sequence[AcousticFeatures],
) -> SpeakerBaseline:
    """Compute robust median acoustic baseline for a speaker from their neutral/all clips."""
    if not features_list:
        return SpeakerBaseline(speaker_id=speaker_id)

    rms_vals = [f.rms_dbfs for f in features_list if f.rms_dbfs > -80.0]
    f0_vals = [f.f0_median_hz for f in features_list if f.f0_median_hz > 50.0]
    tilt_vals = [f.effort_tilt_db for f in features_list]
    flat_vals = [f.spectral_flatness for f in features_list]
    wpm_vals = [f.speaking_rate_wpm for f in features_list if f.speaking_rate_wpm > 30.0]

    return SpeakerBaseline(
        speaker_id=speaker_id,
        rms_dbfs=round(float(np.median(rms_vals)) if rms_vals else -22.0, 2),
        f0_median_hz=round(float(np.median(f0_vals)) if f0_vals else 165.0, 2),
        effort_tilt_db=round(float(np.median(tilt_vals)) if tilt_vals else -6.0, 2),
        spectral_flatness=round(float(np.median(flat_vals)) if flat_vals else 0.08, 4),
        wpm=round(float(np.median(wpm_vals)) if wpm_vals else 145.0, 1),
        num_samples=len(features_list),
    )


# Common English stop words that rarely carry semantic emphasis unless strongly stressed
_FUNCTION_WORDS = frozenset(
    {
        "a", "an", "the", "and", "or", "of", "to", "in", "on", "at", "for",
        "with", "by", "from", "as", "is", "are", "was", "were", "be", "been",
        "it", "its", "that", "this", "these", "those", "he", "she", "we", "they",
    }
)


def extract_word_prominence(
    audio: np.ndarray,
    sr: int,
    word_timestamps: Sequence[tuple[str, float, float]],
    prominence_threshold: float = 1.65,
    max_emphasized_ratio: float = 0.25,
) -> list[WordAcousticFeatures]:
    """Score acoustic prominence for every aligned word to detect <emphasis>.

    Combines local RMS energy delta, local pitch peak (semitones above utterance
    median), and length-normalized word duration z-score.
    """
    if not word_timestamps:
        return []

    x = np.asarray(audio, dtype=np.float32)
    n_samples = len(x)
    f0_all, voiced_all = estimate_f0_yin(x, sr=sr, hop_ms=10.0)
    voiced_f0_vals = f0_all[voiced_all & (f0_all > 0)]
    utt_f0_med = float(np.median(voiced_f0_vals)) if len(voiced_f0_vals) > 0 else 0.0

    word_rms_list: list[float] = []
    word_f0_list: list[float] = []
    word_dur_per_char: list[float] = []
    raw_durs: list[float] = []

    for word, start_s, end_s in word_timestamps:
        s_idx = max(0, min(n_samples - 1, int(start_s * sr)))
        e_idx = max(s_idx + 1, min(n_samples, int(end_s * sr)))
        seg = x[s_idx:e_idx]
        rms_db = float(20.0 * np.log10(float(np.sqrt(np.mean(seg**2) + EPS)) + EPS))
        word_rms_list.append(rms_db)

        f_start = int(start_s * 100.0)
        f_end = max(f_start + 1, int(end_s * 100.0))
        seg_f0 = f0_all[f_start:min(len(f0_all), f_end)]
        seg_v = voiced_all[f_start:min(len(voiced_all), f_end)]
        valid = seg_f0[seg_v & (seg_f0 > 0)]
        f0_pk = float(np.percentile(valid, 85)) if len(valid) > 0 else 0.0
        word_f0_list.append(f0_pk)

        dur = max(0.03, end_s - start_s)
        raw_durs.append(dur)
        clean_chars = max(2, sum(ch.isalnum() for ch in word))
        word_dur_per_char.append(dur / clean_chars)

    utt_rms_med = float(np.median(word_rms_list))
    dpc_arr = np.array(word_dur_per_char, dtype=np.float64)
    dpc_med = float(np.median(dpc_arr))
    dpc_std = float(np.std(dpc_arr)) + 1e-4

    results: list[WordAcousticFeatures] = []
    for idx, (word, start_s, end_s) in enumerate(word_timestamps):
        # Local neighbor RMS comparison (window +-2 words)
        lo = max(0, idx - 2)
        hi = min(len(word_rms_list), idx + 3)
        neighbors = [word_rms_list[j] for j in range(lo, hi) if j != idx]
        local_ref_rms = float(np.median(neighbors)) if neighbors else utt_rms_med
        rms_delta = word_rms_list[idx] - local_ref_rms

        f0_delta_st = (
            hz_to_semitones(word_f0_list[idx], utt_f0_med)
            if (word_f0_list[idx] > 0 and utt_f0_med > 0)
            else 0.0
        )
        dur_z = (word_dur_per_char[idx] - dpc_med) / dpc_std

        # Weighted prominence score (calibrated so +3.5 dB or +3.5 st pitch spike crosses threshold)
        score = 0.45 * (rms_delta / 2.2) + 0.35 * (max(0.0, f0_delta_st) / 2.5) + 0.20 * max(0.0, dur_z)

        # Slightly raise threshold for stop words (except contrastive demonstratives like "this"/"that"/"not")
        clean_w = "".join(ch for ch in word.lower() if ch.isalpha())
        effective_thresh = prominence_threshold
        if clean_w in _FUNCTION_WORDS and clean_w not in {"this", "that", "not", "no"}:
            effective_thresh += 0.6

        results.append(
            WordAcousticFeatures(
                word=word,
                start_sec=round(start_s, 3),
                end_sec=round(end_s, 3),
                duration_sec=round(raw_durs[idx], 3),
                rms_dbfs=round(word_rms_list[idx], 2),
                f0_peak_hz=round(word_f0_list[idx], 2),
                rms_delta_db=round(rms_delta, 2),
                f0_delta_semitones=round(f0_delta_st, 2),
                duration_zscore=round(float(dur_z), 2),
                prominence_score=round(float(score), 3),
                is_emphasized=(score >= effective_thresh and rms_delta > 1.2),
            )
        )

    # Cap total emphasized words per utterance to avoid noisy over-tagging
    max_emph = max(1, int(len(results) * max_emphasized_ratio)) if len(results) >= 3 else 1
    flagged = [i for i, r in enumerate(results) if r.is_emphasized]
    if len(flagged) > max_emph:
        flagged.sort(key=lambda i: results[i].prominence_score, reverse=True)
        keep = set(flagged[:max_emph])
        for i in flagged:
            if i not in keep:
                results[i].is_emphasized = False

    return results
