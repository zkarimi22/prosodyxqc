"""Developer dictation CLI: transcribe file or live microphone and format for downstream LLMs."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Optional

from rich.console import Console
from rich.panel import Panel

from prosodyxqc.audio.io import TARGET_SAMPLE_RATE, save_audio
from prosodyxqc.inference.transcriber import ProsodyTranscriber

console = Console()


def record_microphone_wav(duration_sec: float = 5.0, sr: int = TARGET_SAMPLE_RATE) -> Path:
    """Record mono 16kHz audio from default microphone (requires `pip install prosodyxqc[mic]`)."""
    import sounddevice as sd  # type: ignore

    console.print(f"[bold cyan]Recording {duration_sec:.1f}s from microphone... Speak now![/bold cyan]")
    audio = sd.rec(int(duration_sec * sr), samplerate=sr, channels=1, dtype="float32")
    sd.wait()
    console.print("[green]Recording finished.[/green]")
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp.close()
    save_audio(tmp.name, audio[:, 0], sr=sr)
    return Path(tmp.name)


def build_llm_messages(tagged_transcript: str, profile: str = "standard") -> list[dict[str, str]]:
    """Build OpenAI/Anthropic/Gemini-ready message list pairing prosody system prompt + dictation."""
    from prosodyxqc.inference.prompts import get_system_prompt

    return [
        {"role": "system", "content": get_system_prompt(profile)},
        {"role": "user", "content": tagged_transcript},
    ]


def send_to_openai_compatible_llm(
    tagged_transcript: str,
    model: str = "gpt-4o-mini",
    profile: str = "standard",
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
) -> str:
    """Send a prosody-tagged transcript to any OpenAI-compatible Chat Completions endpoint."""
    import httpx

    resolved_url = (base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
    resolved_key = api_key or os.environ.get("OPENAI_API_KEY") or ""
    if not resolved_key and "localhost" not in resolved_url and "127.0.0.1" not in resolved_url:
        raise RuntimeError("Set OPENAI_API_KEY (or --base-url for local Ollama/vLLM) to query a downstream LLM.")

    payload = {
        "model": model,
        "messages": build_llm_messages(tagged_transcript, profile=profile),
    }
    headers = {"Authorization": f"Bearer {resolved_key}", "Content-Type": "application/json"}
    resp = httpx.post(f"{resolved_url}/chat/completions", json=payload, headers=headers, timeout=60.0)
    resp.raise_for_status()
    return str(resp.json()["choices"][0]["message"]["content"])


def run_dictate_cli(args: argparse.Namespace) -> None:
    transcriber = ProsodyTranscriber(
        model_path=args.model,
        backend=args.backend,
        device=args.device,
    )

    audio_path: Path
    cleanup_tmp = False
    if args.audio is not None:
        audio_path = Path(args.audio)
    elif args.mic:
        audio_path = record_microphone_wav(duration_sec=args.seconds)
        cleanup_tmp = True
    else:
        raise SystemExit("Provide either --audio <file.wav> or --mic")

    try:
        result = transcriber.transcribe_file(
            audio_path=audio_path,
            reference_plain_text=args.preview_text,
        )
    finally:
        if cleanup_tmp:
            audio_path.unlink(missing_ok=True)

    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
        return

    console.print(
        Panel(
            f"[bold white]{result.tagged_text}[/bold white]\n\n"
            f"[dim]Plain:[/dim] {result.plain_text}\n"
            f"[dim]Tags:[/dim] {result.tags_detected or ['(neutral)']}  "
            f"[dim]Emphasis:[/dim] {result.emphasized_words or ['(none)']}\n"
            f"[dim]Backend:[/dim] {result.backend} | "
            f"[dim]Audio:[/dim] {result.audio_duration_sec:.2f}s | "
            f"[dim]Latency:[/dim] {result.latency_ms:.1f}ms (RTF={result.realtime_factor:.3f})",
            title="ProsodyXQC Dictation Output",
            border_style="cyan",
        )
    )

    if args.llm_model:
        reply = send_to_openai_compatible_llm(
            tagged_transcript=result.tagged_text,
            model=args.llm_model,
            profile=args.prompt_profile,
            base_url=args.llm_base_url,
        )
        console.print(Panel(reply, title=f"Downstream LLM ({args.llm_model})", border_style="green"))
