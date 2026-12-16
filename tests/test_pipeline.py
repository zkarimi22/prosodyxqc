"""Tests for pipeline components: aligner, splicer, emotion mapping, and multi-segment packer."""

from pathlib import Path

import numpy as np

from prosodyxqc.audio.augment import apply_prosody_dsp
from prosodyxqc.audio.features import SpeakerBaseline
from prosodyxqc.audio.io import TARGET_SAMPLE_RATE, save_audio
from prosodyxqc.pipeline.aligner import EnergyVADAligner
from prosodyxqc.pipeline.emotion import map_upstream_label
from prosodyxqc.pipeline.packer import pack_utterances
from prosodyxqc.pipeline.splicer import ProsodySplicer


def _voiced(duration: float = 1.5, f0: float = 175.0) -> np.ndarray:
    t = np.arange(int(duration * TARGET_SAMPLE_RATE), dtype=np.float32) / TARGET_SAMPLE_RATE
    sig = np.sin(2 * np.pi * f0 * t) + 0.5 * np.sin(2 * np.pi * 2 * f0 * t)
    return (sig * 0.1).astype(np.float32)


def test_energy_vad_aligner():
    wav = _voiced(2.0)
    aligner = EnergyVADAligner()
    words = aligner.align(wav, TARGET_SAMPLE_RATE, "Check the deployment logs immediately")
    assert len(words) == 5
    assert words[0].start >= 0.0
    assert words[-1].end <= 2.01
    for i in range(len(words) - 1):
        assert words[i].end <= words[i + 1].start + 0.01


def test_upstream_label_mapping():
    assert map_upstream_label("whisper") == ("whisper", None)
    assert map_upstream_label("happy") == (None, "excited")
    assert map_upstream_label("confused") == (None, "frustrated")
    assert map_upstream_label("default") == (None, None)


def test_splicer_neutral_control_stays_untagged():
    splicer = ProsodySplicer()
    wav = apply_prosody_dsp(_voiced(1.5), intensity="shout", base_dbfs=-22.0)
    rec = splicer.label_utterance(
        sample_id="neut_1",
        audio=wav,
        sr=TARGET_SAMPLE_RATE,
        plain_text="Please summarize the report.",
        audio_path="dummy.wav",
        is_neutral_control=True,
    )
    assert rec.tagged_text == "Please summarize the report."
    assert rec.intensity is None
    assert rec.emotion is None


def test_splicer_and_packer(tmp_path: Path):
    splicer = ProsodySplicer()
    baseline = SpeakerBaseline(speaker_id="spk", rms_dbfs=-22.0, f0_median_hz=175.0)
    rng = np.random.default_rng(1)

    w_whisp = apply_prosody_dsp(_voiced(1.5), intensity="whisper", base_dbfs=-22.0, rng=rng)
    w_loud = apply_prosody_dsp(_voiced(1.5), intensity="loud", emotion="frustrated", base_dbfs=-22.0, rng=rng)

    p1 = tmp_path / "w1.wav"
    p2 = tmp_path / "w2.wav"
    save_audio(p1, w_whisp)
    save_audio(p2, w_loud)

    r1 = splicer.label_utterance("id1", w_whisp, TARGET_SAMPLE_RATE, "Keep this quiet.", str(p1), baseline=baseline)
    r2 = splicer.label_utterance(
        "id2", w_loud, TARGET_SAMPLE_RATE, "Why is this broken?!", str(p2), baseline=baseline, upstream_style="frustrated"
    )
    assert r1.intensity == "whisper"
    assert r2.intensity == "loud"
    assert r2.emotion == "frustrated"
    assert r1.schema_valid and r2.schema_valid

    packed = pack_utterances([r1.to_dict(), r2.to_dict()], output_audio_dir=tmp_path / "packed", num_packed=2, seed=42)
    assert len(packed) == 2
    assert all(p["schema_valid"] for p in packed)
    assert all(Path(p["audio_path"]).exists() for p in packed)
