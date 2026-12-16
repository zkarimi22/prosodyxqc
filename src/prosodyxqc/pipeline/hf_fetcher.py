"""Fetch real open-source expressive & neutral speech clips from Hugging Face.

Uses the lightweight Hugging Face Datasets Server HTTP API so starter datasets
can be downloaded on any machine (even without installing multi-GB parquet/torch
stacks), while full-scale cloud runs can stream entire corpora via HF `datasets`.
"""

from __future__ import annotations

import json
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import httpx

from prosodyxqc.audio.io import TARGET_SAMPLE_RATE, load_audio, save_audio

HF_ROWS_URL = "https://datasets-server.huggingface.co/rows"
HF_FILTER_URL = "https://datasets-server.huggingface.co/filter"


@dataclass
class RawAudioItem:
    id: str
    audio_path: str
    plain_text: str
    speaker_id: str
    source: str
    upstream_style: Optional[str]
    is_neutral_control: bool
    duration_sec: float

    def to_dict(self) -> dict:
        return asdict(self)


def _download_and_save_wav(
    client: httpx.Client,
    url: str,
    out_wav: Path,
) -> float:
    """Download audio from URL, decode to 16kHz mono float32 without normalizing loudness."""
    resp = client.get(url, follow_redirects=True, timeout=30.0)
    resp.raise_for_status()
    suffix = ".flac" if "flac" in url.lower() else (".mp3" if "mp3" in url.lower() else ".wav")
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as tmp:
        tmp.write(resp.content)
        tmp.flush()
        wav, sr = load_audio(tmp.name, target_sr=TARGET_SAMPLE_RATE)
    save_audio(out_wav, wav, sr=TARGET_SAMPLE_RATE)
    return round(len(wav) / float(sr), 3)


def fetch_expresso_samples(
    output_dir: Path,
    styles: tuple[str, ...] = ("whisper", "happy", "sad", "confused", "laughing", "enunciated", "default"),
    per_style: int = 4,
    base_dir: Optional[Path] = None,
) -> list[RawAudioItem]:
    """Fetch balanced expressive human speech clips from Meta AI's `ylacombe/expresso`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    items: list[RawAudioItem] = []

    with httpx.Client(timeout=30.0) as client:
        for style in styles:
            params = {
                "dataset": "ylacombe/expresso",
                "config": "read",
                "split": "train",
                "where": f'"style"=\'{style}\'',
                "offset": 0,
                "length": per_style,
            }
            try:
                r = client.get(HF_FILTER_URL, params=params)
                r.raise_for_status()
                rows = r.json().get("rows", [])
            except Exception:
                rows = []

            for row_wrap in rows:
                row = row_wrap.get("row", {})
                audio_list = row.get("audio") or []
                if not audio_list or not isinstance(audio_list, list):
                    continue
                src_url = audio_list[0].get("src")
                text = str(row.get("text", "")).strip()
                clip_id = str(row.get("id", f"expresso_{style}_{len(items)}")).replace("/", "_")
                spk = f"expresso_{row.get('speaker_id', 'ex01')}"
                if not src_url or not text:
                    continue
                out_wav = output_dir / f"{clip_id}.wav"
                try:
                    dur = _download_and_save_wav(client, src_url, out_wav)
                except Exception:
                    continue
                if dur < 0.4 or dur > 25.0:
                    out_wav.unlink(missing_ok=True)
                    continue
                rel_p = (
                    str(out_wav.relative_to(base_dir))
                    if (base_dir is not None and out_wav.is_relative_to(base_dir))
                    else str(out_wav)
                )
                items.append(
                    RawAudioItem(
                        id=clip_id,
                        audio_path=rel_p,
                        plain_text=text,
                        speaker_id=spk,
                        source="ylacombe/expresso",
                        upstream_style=style,
                        is_neutral_control=(style == "default"),
                        duration_sec=dur,
                    )
                )
    return items


def fetch_librispeech_neutral_samples(
    output_dir: Path,
    num_samples: int = 16,
    offset: int = 0,
    base_dir: Optional[Path] = None,
) -> list[RawAudioItem]:
    """Fetch clean neutral human speech controls from `openslr/librispeech_asr` (validation.clean)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    items: list[RawAudioItem] = []

    with httpx.Client(timeout=30.0) as client:
        params = {
            "dataset": "openslr/librispeech_asr",
            "config": "all",
            "split": "validation.clean",
            "offset": offset,
            "length": num_samples,
        }
        try:
            r = client.get(HF_ROWS_URL, params=params)
            r.raise_for_status()
            rows = r.json().get("rows", [])
        except Exception:
            rows = []

        for row_wrap in rows:
            row = row_wrap.get("row", {})
            audio_list = row.get("audio") or []
            if not audio_list or not isinstance(audio_list, list):
                continue
            src_url = audio_list[0].get("src")
            raw_text = str(row.get("text", "")).strip()
            if not src_url or not raw_text:
                continue
            # LibriSpeech transcripts are ALL CAPS; normalize to clean sentence case
            text = raw_text[0].upper() + raw_text[1:].lower()
            clip_id = f"libri_{str(row.get('id', len(items))).replace('/', '_')}"
            spk = f"libri_{row.get('speaker_id', 'spk')}"
            out_wav = output_dir / f"{clip_id}.wav"
            try:
                dur = _download_and_save_wav(client, src_url, out_wav)
            except Exception:
                continue
            if dur < 0.5 or dur > 25.0:
                out_wav.unlink(missing_ok=True)
                continue
            rel_p = (
                str(out_wav.relative_to(base_dir))
                if (base_dir is not None and out_wav.is_relative_to(base_dir))
                else str(out_wav)
            )
            items.append(
                RawAudioItem(
                    id=clip_id,
                    audio_path=rel_p,
                    plain_text=text,
                    speaker_id=spk,
                    source="openslr/librispeech_asr",
                    upstream_style="neutral",
                    is_neutral_control=True,
                    duration_sec=dur,
                )
            )
    return items


def save_raw_manifest(items: list[RawAudioItem], manifest_path: Path) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item.to_dict(), ensure_ascii=False) + "\n")
