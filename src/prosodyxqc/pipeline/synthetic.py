"""Synthetic Prosody-Aware LLM Dictation Generator (edge-tts + exact WordBoundary + DSP).

Generates realistic developer & everyday LLM voice-dictation speech clips across
every ProsodyXQC tag (whisper, calm, loud, shout, excited, frustrated, angry, sad,
urgent, <emphasis>, contrastive multi-clause transitions, and neutral controls).

Because `edge-tts` emits exact millisecond WordBoundary events, we can apply
word-level acoustic stress DSP directly to the target emphasized word(s) and
preserve exact ground-truth word timestamps!
"""

from __future__ import annotations

import asyncio
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from prosodyxqc.audio.augment import apply_prosody_dsp, apply_word_emphasis_dsp
from prosodyxqc.audio.io import TARGET_SAMPLE_RATE, load_audio, save_audio
from prosodyxqc.pipeline.aligner import WordTimestamp
from prosodyxqc.schema.tags import canonicalize_tagged_text, render_segment_tags, validate_tagged_text

DEFAULT_VOICES: tuple[str, ...] = (
    "en-US-AndrewNeural",
    "en-US-AriaNeural",
    "en-US-GuyNeural",
    "en-US-JennyNeural",
    "en-US-ChristopherNeural",
    "en-GB-SoniaNeural",
)


@dataclass(frozen=True)
class SyntheticSpec:
    """Blueprint for a single synthetic LLM-dictation utterance."""

    prompt_id: str
    plain_text: str
    intensity: Optional[str] = None
    emotion: Optional[str] = None
    emphasis_words: tuple[str, ...] = ()
    rate: str = "+0%"
    pitch: str = "+0Hz"
    is_neutral: bool = False


@dataclass(frozen=True)
class ContrastiveSpec:
    """Blueprint for a two-clause contrastive dictation utterance (e.g. calm -> loud+frustrated)."""

    prompt_id: str
    clauses: tuple[SyntheticSpec, ...]


# Curated developer & LLM voice-dictation scenarios covering every tag + clean neutral controls
SYNTHETIC_DICTATION_SPECS: tuple[SyntheticSpec, ...] = (
    # --- WHISPER ---
    SyntheticSpec("syn_whisp_01", "Hey, keep this quiet, what if we rewrite the parser in Rust over the weekend?", intensity="whisper", rate="-8%", pitch="-4Hz"),
    SyntheticSpec("syn_whisp_02", "Do not tell the client yet, I think the staging database password leaked.", intensity="whisper", rate="-10%", pitch="-5Hz"),
    SyntheticSpec("syn_whisp_03", "Quick note to self, draft a counter offer before tomorrow morning.", intensity="whisper", rate="-6%", pitch="-3Hz"),
    SyntheticSpec("syn_whisp_04", "I am sitting in an open office, just summarize this confidential contract quietly.", intensity="whisper", rate="-8%", pitch="-4Hz"),
    SyntheticSpec("syn_whisp_05", "Psst, look at line forty two, that looks like a hidden backdoor.", intensity="whisper", emphasis_words=("forty",), rate="-8%", pitch="-4Hz"),
    SyntheticSpec("syn_whisp_06", "Remind me later to cancel that expensive cloud subscription.", intensity="whisper", rate="-6%", pitch="-2Hz"),

    # --- CALM ---
    SyntheticSpec("syn_calm_01", "Take a breath and walk me through the stack trace step by step.", intensity="calm", rate="-10%", pitch="-4Hz"),
    SyntheticSpec("syn_calm_02", "No rush on this one, just refactor the billing module cleanly when you have time.", intensity="calm", rate="-10%", pitch="-5Hz"),
    SyntheticSpec("syn_calm_03", "Let us pause, review the architecture diagram, and simplify the retry logic.", intensity="calm", rate="-8%", pitch="-3Hz"),
    SyntheticSpec("syn_calm_04", "I told you to check the deployment logs before pushing another hotfix.", intensity="calm", rate="-6%", pitch="-3Hz"),
    SyntheticSpec("syn_calm_05", "Explain how LoRA rank affects memory usage in plain, simple language.", intensity="calm", rate="-8%", pitch="-3Hz"),

    # --- LOUD ---
    SyntheticSpec("syn_loud_01", "Hey, turn off the auto scaler right now before the bill spikes!", intensity="loud", rate="+8%", pitch="+8Hz"),
    SyntheticSpec("syn_loud_02", "Listen carefully, we need to roll back release version three point two!", intensity="loud", emphasis_words=("roll",), rate="+6%", pitch="+7Hz"),
    SyntheticSpec("syn_loud_03", "Check the Kubernetes pod logs on cluster west right now!", intensity="loud", rate="+8%", pitch="+8Hz"),
    SyntheticSpec("syn_loud_04", "Make sure every single unit test passes before opening the pull request!", intensity="loud", emphasis_words=("every",), rate="+6%", pitch="+6Hz"),
    SyntheticSpec("syn_loud_05", "Do not touch the primary database without taking a snapshot first!", intensity="loud", emphasis_words=("primary",), rate="+5%", pitch="+7Hz"),

    # --- SHOUT ---
    SyntheticSpec("syn_shout_01", "Stop the migration immediately, you are dropping the live users table!", intensity="shout", emotion="urgent", emphasis_words=("Stop",), rate="+16%", pitch="+16Hz"),
    SyntheticSpec("syn_shout_02", "Why did the deployment script delete the entire production bucket?!", intensity="shout", emotion="angry", emphasis_words=("entire",), rate="+12%", pitch="+15Hz"),
    SyntheticSpec("syn_shout_03", "Shut down the payment gateway right now, it is double charging everyone!", intensity="shout", emotion="urgent", rate="+18%", pitch="+16Hz"),
    SyntheticSpec("syn_shout_04", "I literally just told you not to force push to main!", intensity="shout", emotion="angry", emphasis_words=("not",), rate="+14%", pitch="+14Hz"),
    SyntheticSpec("syn_shout_05", "Abort the build right now, the API keys are in the commit!", intensity="shout", emotion="urgent", rate="+16%", pitch="+15Hz"),

    # --- EXCITED ---
    SyntheticSpec("syn_exc_01", "Oh awesome, the LoRA adapter finally converged and the validation loss dropped by half!", emotion="excited", emphasis_words=("half",), rate="+14%", pitch="+14Hz"),
    SyntheticSpec("syn_exc_02", "Whoa, the latency just went from two seconds down to eighty milliseconds!", emotion="excited", emphasis_words=("eighty",), rate="+15%", pitch="+15Hz"),
    SyntheticSpec("syn_exc_03", "Yes! That new feature extractor fixed every single edge case on the first try!", intensity="loud", emotion="excited", rate="+14%", pitch="+16Hz"),
    SyntheticSpec("syn_exc_04", "I cannot believe this actually works offline on a laptop GPU!", emotion="excited", rate="+12%", pitch="+12Hz"),
    SyntheticSpec("syn_exc_05", "Ship it! Write up a punchy launch announcement for Hacker News!", intensity="loud", emotion="excited", rate="+14%", pitch="+14Hz"),

    # --- FRUSTRATED ---
    SyntheticSpec("syn_frust_01", "Ugh, why is this webhook still returning a five hundred error after three fixes?", emotion="frustrated", emphasis_words=("still",), rate="+4%", pitch="+5Hz"),
    SyntheticSpec("syn_frust_02", "I have pasted this exact TypeScript error four times and it is still broken.", emotion="frustrated", emphasis_words=("four",), rate="+3%", pitch="+4Hz"),
    SyntheticSpec("syn_frust_03", "Come on, why does Docker keep hanging on the dependency install step?!", intensity="loud", emotion="frustrated", rate="+6%", pitch="+8Hz"),
    SyntheticSpec("syn_frust_04", "Honestly, this authentication library makes zero sense, just show me a minimal working example.", emotion="frustrated", rate="+4%", pitch="+5Hz"),
    SyntheticSpec("syn_frust_05", "Why is the CI pipeline failing again when every single test passed locally?!", intensity="loud", emotion="frustrated", emphasis_words=("locally",), rate="+6%", pitch="+7Hz"),
    SyntheticSpec("syn_frust_06", "No, that is not what I asked, stop rewriting the whole file and only patch the parser.", emotion="frustrated", emphasis_words=("only",), rate="+5%", pitch="+5Hz"),

    # --- ANGRY ---
    SyntheticSpec("syn_ang_01", "This is completely unacceptable, the checkout flow has been broken for two hours!", intensity="loud", emotion="angry", emphasis_words=("two",), rate="+10%", pitch="+10Hz"),
    SyntheticSpec("syn_ang_02", "I explicitly said do not mock the tests, fix the actual underlying bug!", intensity="loud", emotion="angry", emphasis_words=("actual",), rate="+9%", pitch="+10Hz"),
    SyntheticSpec("syn_ang_03", "Whoever removed the rate limiter without a review needs to revert it right now.", emotion="angry", rate="+8%", pitch="+9Hz"),
    SyntheticSpec("syn_ang_04", "Stop apologizing and give me the exact SQL command to recover the table!", intensity="loud", emotion="angry", rate="+10%", pitch="+11Hz"),
    SyntheticSpec("syn_ang_05", "I am sick of this silent failure swallowing every exception in production.", emotion="angry", rate="+7%", pitch="+8Hz"),

    # --- SAD ---
    SyntheticSpec("syn_sad_01", "Well, the startup shut down today, help me draft a goodbye note to the team.", emotion="sad", rate="-16%", pitch="-10Hz"),
    SyntheticSpec("syn_sad_02", "We lost six hours of training checkpoints because the spot instance terminated.", emotion="sad", rate="-14%", pitch="-8Hz"),
    SyntheticSpec("syn_sad_03", "I really thought that experiment was going to work, I feel completely burned out.", emotion="sad", rate="-16%", pitch="-9Hz"),
    SyntheticSpec("syn_sad_04", "Please help me write an apology email to our early users about the outage.", emotion="sad", rate="-12%", pitch="-7Hz"),
    SyntheticSpec("syn_sad_05", "Nothing I tried today worked, maybe we should just shelve this feature for now.", emotion="sad", rate="-15%", pitch="-9Hz"),

    # --- URGENT ---
    SyntheticSpec("syn_urg_01", "Quick, production latency just jumped to twelve seconds, give me the top three checks!", emotion="urgent", emphasis_words=("twelve",), rate="+22%", pitch="+10Hz"),
    SyntheticSpec("syn_urg_02", "We have a demo in five minutes and the login button stopped responding, help me debug fast!", intensity="loud", emotion="urgent", emphasis_words=("five",), rate="+24%", pitch="+12Hz"),
    SyntheticSpec("syn_urg_03", "Hurry, draft an incident status update while I restart the Redis cluster!", emotion="urgent", rate="+22%", pitch="+9Hz"),
    SyntheticSpec("syn_urg_04", "Immediate priority, rotate all exposed webhook secrets and verify the audit log!", intensity="loud", emotion="urgent", rate="+20%", pitch="+11Hz"),
    SyntheticSpec("syn_urg_05", "Fast, convert this curl request into a Python script before the token expires!", emotion="urgent", rate="+22%", pitch="+8Hz"),

    # --- WORD EMPHASIS DISAMBIGUATION (otherwise neutral) ---
    SyntheticSpec("syn_emph_01", "Edit the production config file, not the staging one.", emphasis_words=("production",)),
    SyntheticSpec("syn_emph_02", "I want to delete the cache, not the database.", emphasis_words=("cache",)),
    SyntheticSpec("syn_emph_03", "Send this report to Sarah today, and copy Marcus tomorrow.", emphasis_words=("Sarah",)),
    SyntheticSpec("syn_emph_04", "Keep the existing function signature, only change the internal loop.", emphasis_words=("only",)),
    SyntheticSpec("syn_emph_05", "Use this endpoint for billing queries, never the legacy route.", emphasis_words=("this",)),
    SyntheticSpec("syn_emph_06", "Do not summarize the whole document, just extract the pricing table.", emphasis_words=("pricing",)),

    # --- CLEAN NEUTRAL CONTROLS (UNTAGGED!) ---
    SyntheticSpec("syn_neut_01", "Write a Python function that parses an ISO timestamp and converts it to UTC.", is_neutral=True),
    SyntheticSpec("syn_neut_02", "Summarize the key differences between LoRA and full parameter fine tuning.", is_neutral=True),
    SyntheticSpec("syn_neut_03", "Create a markdown table comparing Postgres, SQLite, and DuckDB for local analytics.", is_neutral=True),
    SyntheticSpec("syn_neut_04", "Draft a concise weekly status update for the engineering leadership team.", is_neutral=True),
    SyntheticSpec("syn_neut_05", "Convert this JSON payload into a typed Pydantic model with validation.", is_neutral=True),
    SyntheticSpec("syn_neut_06", "List five practical unit tests for a rate limiting middleware in FastAPI.", is_neutral=True),
    SyntheticSpec("syn_neut_07", "Explain how CTranslate2 int8 quantization speeds up Whisper decoding on CPU.", is_neutral=True),
    SyntheticSpec("syn_neut_08", "Add docstrings and type annotations to the audio loader module.", is_neutral=True),
    SyntheticSpec("syn_neut_09", "Generate a regular expression that validates semantic version strings.", is_neutral=True),
    SyntheticSpec("syn_neut_10", "Compare cosine learning rate schedules with linear warmup for small datasets.", is_neutral=True),
    SyntheticSpec("syn_neut_11", "Help me organize my grocery list into produce, dairy, and pantry sections.", is_neutral=True),
    SyntheticSpec("syn_neut_12", "Translate these three release notes into clean, idiomatic Spanish.", is_neutral=True),
    SyntheticSpec("syn_neut_13", "Give me a short checklist for deploying a static site to Cloudflare Pages.", is_neutral=True),
    SyntheticSpec("syn_neut_14", "What is the time complexity of merging k sorted linked lists using a min heap?", is_neutral=True),
)

CONTRASTIVE_SPECS: tuple[ContrastiveSpec, ...] = (
    ContrastiveSpec(
        "syn_contrast_01",
        (
            SyntheticSpec("c1a", "I told you to check the deployment logs,", intensity="calm", rate="-6%", pitch="-3Hz"),
            SyntheticSpec("c1b", "why is the webhook still failing?!", intensity="loud", emotion="frustrated", emphasis_words=("still",), rate="+10%", pitch="+10Hz"),
        ),
    ),
    ContrastiveSpec(
        "syn_contrast_02",
        (
            SyntheticSpec("c2a", "Hey, come closer so nobody hears this,", intensity="whisper", rate="-8%", pitch="-4Hz"),
            SyntheticSpec("c2b", "we actually just won the enterprise contract!", intensity="loud", emotion="excited", emphasis_words=("won",), rate="+14%", pitch="+14Hz"),
        ),
    ),
    ContrastiveSpec(
        "syn_contrast_03",
        (
            SyntheticSpec("c3a", "Everything looked totally fine five minutes ago,", intensity="calm", rate="-6%", pitch="-2Hz"),
            SyntheticSpec("c3b", "stop the rollout right now, error rates just hit forty percent!", intensity="shout", emotion="urgent", emphasis_words=("stop",), rate="+20%", pitch="+16Hz"),
        ),
    ),
    ContrastiveSpec(
        "syn_contrast_04",
        (
            SyntheticSpec("c4a", "I tried to stay patient through three broken builds,", intensity="calm", rate="-8%", pitch="-3Hz"),
            SyntheticSpec("c4b", "fix the broken migration before touching anything else!", intensity="loud", emotion="angry", emphasis_words=("fix",), rate="+10%", pitch="+11Hz"),
        ),
    ),
    ContrastiveSpec(
        "syn_contrast_05",
        (
            SyntheticSpec("c5a", "Wait a second, let me double check the invoice,", is_neutral=True),
            SyntheticSpec("c5b", "oh no, they billed us ten thousand dollars by mistake!", intensity="loud", emotion="urgent", emphasis_words=("ten",), rate="+18%", pitch="+13Hz"),
        ),
    ),
    ContrastiveSpec(
        "syn_contrast_06",
        (
            SyntheticSpec("c6a", "I thought we had fixed the memory leak yesterday,", emotion="sad", rate="-12%", pitch="-7Hz"),
            SyntheticSpec("c6b", "oh wait, it was just a stale container, the new build is rock solid!", emotion="excited", rate="+14%", pitch="+14Hz"),
        ),
    ),
)


async def _synthesize_edge_tts(
    text: str,
    voice: str,
    rate: str = "+0%",
    pitch: str = "+0Hz",
) -> tuple[np.ndarray, int, list[WordTimestamp]]:
    """Synthesize speech via edge-tts and extract exact WordBoundary timestamps."""
    import edge_tts  # type: ignore

    communicate = edge_tts.Communicate(text=text, voice=voice, rate=rate, pitch=pitch)
    audio_bytes = bytearray()
    word_ts: list[WordTimestamp] = []

    async for chunk in communicate.stream():
        ctype = chunk.get("type")
        if ctype == "audio":
            audio_bytes.extend(chunk["data"])
        elif ctype == "WordBoundary":
            # edge-tts offsets/durations are in 100-nanosecond ticks (1e-7 sec)
            start_s = float(chunk["offset"]) / 1e7
            dur_s = float(chunk["duration"]) / 1e7
            w_text = str(chunk["text"]).strip()
            if w_text:
                word_ts.append(
                    WordTimestamp(
                        word=w_text,
                        start=round(start_s, 3),
                        end=round(start_s + dur_s, 3),
                        confidence=1.0,
                    )
                )

    if not audio_bytes:
        raise RuntimeError(f"edge-tts returned empty audio for: {text!r}")

    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=True) as tmp:
        tmp.write(audio_bytes)
        tmp.flush()
        wav, sr = load_audio(tmp.name, target_sr=TARGET_SAMPLE_RATE)

    return wav, sr, word_ts


def _find_emphasis_indices(plain_text: str, emphasis_words: tuple[str, ...]) -> set[int]:
    if not emphasis_words:
        return set()
    targets = {w.lower().strip(".,?!;:") for w in emphasis_words}
    indices: set[int] = set()
    for idx, tok in enumerate(plain_text.split()):
        clean = re.sub(r"[^a-zA-Z0-9']", "", tok).lower()
        if clean in targets:
            indices.add(idx)
            break  # Emphasize first occurrence unless multiple explicitly requested
    return indices


def _apply_spec_to_audio(
    wav: np.ndarray,
    sr: int,
    spec: SyntheticSpec,
    word_ts: list[WordTimestamp],
    rng: np.random.Generator,
) -> tuple[np.ndarray, str, list[str]]:
    """Apply prosody DSP + word-level emphasis DSP and render canonical gold tagged transcript."""
    processed = apply_prosody_dsp(
        wav,
        sr=sr,
        intensity=None if spec.is_neutral else spec.intensity,
        emotion=None if spec.is_neutral else spec.emotion,
        base_dbfs=-22.0,
        rng=rng,
    )

    words = spec.plain_text.split()
    emph_indices = set() if spec.is_neutral else _find_emphasis_indices(spec.plain_text, spec.emphasis_words)

    # Boost the actual acoustic window of any emphasized word using exact TTS word boundaries
    emphasized_words_out: list[str] = []
    if emph_indices:
        # Match target words to WordBoundary timestamps
        target_clean = {
            re.sub(r"[^a-zA-Z0-9']", "", words[i]).lower() for i in emph_indices
        }
        for wt in word_ts:
            wt_clean = re.sub(r"[^a-zA-Z0-9']", "", wt.word).lower()
            if wt_clean in target_clean:
                processed = apply_word_emphasis_dsp(
                    processed, sr=sr, start_sec=wt.start, end_sec=wt.end, boost_db=5.5
                )
        inner_parts: list[str] = []
        for idx, w in enumerate(words):
            if idx in emph_indices:
                inner_parts.append(f"<emphasis>{w}</emphasis>")
                emphasized_words_out.append(w)
            else:
                inner_parts.append(w)
        inner_text = " ".join(inner_parts)
    else:
        inner_text = spec.plain_text

    if spec.is_neutral:
        tagged = spec.plain_text
    else:
        tagged = render_segment_tags(
            inner_text,
            intensity=spec.intensity,
            emotion=spec.emotion,
            close_order="lifo",
        )
        tagged = canonicalize_tagged_text(tagged, close_order="lifo")

    return processed, tagged, emphasized_words_out


async def _generate_all_async(
    output_dir: Path,
    voices: tuple[str, ...] = DEFAULT_VOICES,
    seed: int = 42,
    base_dir: Optional[Path] = None,
    max_concurrency: int = 4,
) -> list[dict]:
    output_dir.mkdir(parents=True, exist_ok=True)
    sem = asyncio.Semaphore(max_concurrency)
    rng_master = np.random.default_rng(seed)
    records: list[dict] = []

    async def _run_single(idx: int, spec: SyntheticSpec) -> Optional[dict]:
        voice = voices[idx % len(voices)]
        local_rng = np.random.default_rng(int(rng_master.integers(0, 1_000_000)))
        async with sem:
            try:
                wav, sr, word_ts = await _synthesize_edge_tts(
                    spec.plain_text, voice=voice, rate=spec.rate, pitch=spec.pitch
                )
            except Exception:
                return None

        processed, tagged, emph_words = _apply_spec_to_audio(wav, sr, spec, word_ts, local_rng)
        out_wav = output_dir / f"{spec.prompt_id}.wav"
        save_audio(out_wav, processed, sr=TARGET_SAMPLE_RATE)

        val = validate_tagged_text(tagged, strict_lifo=True)
        rel_p = (
            str(out_wav.relative_to(base_dir))
            if (base_dir is not None and out_wav.is_relative_to(base_dir))
            else str(out_wav)
        )
        return {
            "id": spec.prompt_id,
            "audio_path": rel_p,
            "plain_text": spec.plain_text,
            "tagged_text": tagged,
            "speaker_id": f"tts_{voice}",
            "source": "synthetic_edge_tts",
            "duration_sec": round(len(processed) / float(TARGET_SAMPLE_RATE), 3),
            "intensity": None if spec.is_neutral else spec.intensity,
            "emotion": None if spec.is_neutral else spec.emotion,
            "emphasized_words": emph_words,
            "is_neutral_control": spec.is_neutral,
            "word_timestamps": [w.to_dict() for w in word_ts],
            "schema_valid": val.is_valid,
        }

    async def _run_contrastive(idx: int, cspec: ContrastiveSpec) -> Optional[dict]:
        voice = voices[(idx + 2) % len(voices)]
        local_rng = np.random.default_rng(int(rng_master.integers(0, 1_000_000)))
        wavs: list[np.ndarray] = []
        tagged_parts: list[str] = []
        plain_parts: list[str] = []
        emph_all: list[str] = []

        async with sem:
            for clause in cspec.clauses:
                try:
                    wav, sr, word_ts = await _synthesize_edge_tts(
                        clause.plain_text, voice=voice, rate=clause.rate, pitch=clause.pitch
                    )
                except Exception:
                    return None
                proc, tagged, emph = _apply_spec_to_audio(wav, sr, clause, word_ts, local_rng)
                if wavs:
                    pause = (local_rng.standard_normal(int(0.32 * sr)) * 1e-4).astype(np.float32)
                    wavs.append(pause)
                wavs.append(proc)
                tagged_parts.append(tagged)
                plain_parts.append(clause.plain_text)
                emph_all.extend(emph)

        combined = np.concatenate(wavs, axis=0)
        out_wav = output_dir / f"{cspec.prompt_id}.wav"
        save_audio(out_wav, combined, sr=TARGET_SAMPLE_RATE)

        combined_tagged = canonicalize_tagged_text(" ".join(tagged_parts), close_order="lifo")
        combined_plain = " ".join(plain_parts)
        val = validate_tagged_text(combined_tagged, strict_lifo=True)
        rel_p = (
            str(out_wav.relative_to(base_dir))
            if (base_dir is not None and out_wav.is_relative_to(base_dir))
            else str(out_wav)
        )
        return {
            "id": cspec.prompt_id,
            "audio_path": rel_p,
            "plain_text": combined_plain,
            "tagged_text": combined_tagged,
            "speaker_id": f"tts_{voice}",
            "source": "synthetic_contrastive",
            "duration_sec": round(len(combined) / float(TARGET_SAMPLE_RATE), 3),
            "intensity": "multi",
            "emotion": "multi",
            "emphasized_words": emph_all,
            "is_neutral_control": False,
            "schema_valid": val.is_valid,
        }

    tasks = [
        _run_single(i, spec) for i, spec in enumerate(SYNTHETIC_DICTATION_SPECS)
    ] + [
        _run_contrastive(i, cspec) for i, cspec in enumerate(CONTRASTIVE_SPECS)
    ]
    results = await asyncio.gather(*tasks)
    for r in results:
        if r is not None:
            records.append(r)
    return records


def generate_synthetic_dictation_dataset(
    output_dir: Path,
    voices: tuple[str, ...] = DEFAULT_VOICES,
    seed: int = 42,
    base_dir: Optional[Path] = None,
) -> list[dict]:
    """Synchronously generate the synthetic LLM-dictation prosody dataset."""
    return asyncio.run(
        _generate_all_async(output_dir=output_dir, voices=voices, seed=seed, base_dir=base_dir)
    )
