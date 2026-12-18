"""Hugging Face Space (Gradio Web App) for ProsodyXQC Live Voice Dictation.

Uses Hugging Face `transformers` (`WhisperForConditionalGeneration` + `WhisperProcessor`)
with ZeroGPU (`@spaces.GPU`) so all 20 registered atomic prosody tokens (IDs 51866..51885)
are decoded losslessly without `faster-whisper`'s `>= timestamp_begin` token filter.
Works on Chromebook, macOS, Windows, iOS, and Android browsers.
"""

from __future__ import annotations

import html
import inspect
import math
import os
import re
import time
from pathlib import Path
from typing import Optional

import gradio as gr
import httpx
import numpy as np
import torch
from scipy.signal import resample_poly
from transformers import WhisperForConditionalGeneration, WhisperProcessor

try:
    import spaces  # Preinstalled on Hugging Face ZeroGPU Spaces

    gpu_decorator = spaces.GPU(duration=30)
except Exception:
    def gpu_decorator(fn):  # type: ignore[misc]
        return fn

REPO_ID = os.environ.get("PROSODYXQC_MODEL_REPO", "zalmaytech/prosodyxqc-whisper-large-v3-turbo")
TARGET_SR = 16_000

TAG_COLORS = {
    "whisper": "#6366f1",
    "calm": "#0ea5e9",
    "loud": "#f59e0b",
    "shout": "#ef4444",
    "excited": "#10b981",
    "frustrated": "#f97316",
    "angry": "#dc2626",
    "sad": "#64748b",
    "urgent": "#e11d48",
    "emphasis": "#a855f7",
}

ALL_TAGS = [
    "[whisper]", "[/whisper]", "[calm]", "[/calm]", "[loud]", "[/loud]", "[shout]", "[/shout]",
    "[excited]", "[/excited]", "[frustrated]", "[/frustrated]", "[angry]", "[/angry]",
    "[sad]", "[/sad]", "[urgent]", "[/urgent]", "<emphasis>", "</emphasis>",
]
TAG_REGEX = re.compile("|".join(re.escape(t) for t in sorted(ALL_TAGS, key=len, reverse=True)))

LLM_PROMPTS = {
    "Standard (Recommended)": (
        "The user is speaking via Prosody-Aware Speech-to-Text. Inline tags indicate how the user spoke:\n"
        "- Volume/intensity: [whisper], [calm], [loud], [shout]\n"
        "- Emotion/affect: [excited], [frustrated], [angry], [sad], [urgent]\n"
        "- Word stress: <emphasis>word</emphasis> (the specific word the user stressed for clarity/contrast)\n"
        "Untagged speech is neutral. Use these cues to match tone, prioritize urgent issues, "
        "de-escalate frustration with direct solutions, respect <emphasis> disambiguation, and "
        "match quiet/discreet context on [whisper]. Respond naturally without explicitly quoting "
        "the raw tag syntax unless asked."
    ),
    "Coding Agent": (
        "You are a senior software engineering assistant receiving live voice dictation from ProsodyXQC. "
        "Inline prosody tags preserve the developer's vocal delivery:\n"
        "- [whisper]: Quiet/private brainstorming. Keep responses concise and discreet.\n"
        "- [calm]: Measured, exploratory tone.\n"
        "- [loud] / [shout]: High urgency or intensity. Cut filler and lead with actionable fixes.\n"
        "- [urgent]: Time-critical incident. Give the highest-impact command or diagnostic first.\n"
        "- [frustrated] / [angry]: Do not over-apologize; directly fix the root cause and respect constraints.\n"
        "- [excited]: Keep momentum high.\n"
        "- [sad]: Respond empathetically and constructively.\n"
        "- <emphasis>word</emphasis>: Treat the emphasized word as the key constraint or contrast.\n"
        "Untagged utterances are neutral. Never echo raw bracket tags back unless asked."
    ),
}

# Load globally at startup per Hugging Face ZeroGPU best practice
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32

print(f"[ProsodyXQC Space] Loading {REPO_ID} on {DEVICE} ({DTYPE})...")
PROCESSOR = WhisperProcessor.from_pretrained(REPO_ID)
MODEL = WhisperForConditionalGeneration.from_pretrained(REPO_ID, torch_dtype=DTYPE).to(DEVICE)
MODEL.eval()
print(f"[ProsodyXQC Space] Ready! Vocab size: {len(PROCESSOR.tokenizer)}")


# Download a few sample test clips from GitHub so users can 1-click test every prosody style
EXAMPLE_SPECS = [
    ("Contrastive: calm -> loud+frustrated", "data/processed/audio/synthetic/syn_contrast_01.wav"),
    ("Real Human Whisper (Expresso)", "data/processed/audio/expresso/ex01_whisper_00001.wav"),
    ("Real Human Happy/Excited (Expresso)", "data/processed/audio/expresso/ex01_happy_00001.wav"),
    ("Real Human Sad (Expresso)", "data/processed/audio/expresso/ex01_sad_00001.wav"),
    ("Shout + Urgent Incident", "data/processed/audio/synthetic/syn_shout_01.wav"),
]


def _fetch_demo_examples() -> list[list[str]]:
    ex_dir = Path("/tmp/prosodyxqc_examples")
    ex_dir.mkdir(parents=True, exist_ok=True)
    base_url = "https://raw.githubusercontent.com/zkarimi22/prosodyxqc/main/"
    examples: list[list[str]] = []
    for _, rel_path in EXAMPLE_SPECS:
        local_p = ex_dir / Path(rel_path).name
        if not local_p.exists():
            try:
                r = httpx.get(base_url + rel_path, timeout=15.0, follow_redirects=True)
                if r.status_code == 200 and len(r.content) > 1000:
                    local_p.write_bytes(r.content)
            except Exception:
                continue
        if local_p.exists():
            examples.append([str(local_p)])
    return examples


DEMO_EXAMPLES = _fetch_demo_examples()


def preprocess_gradio_audio(audio_tuple: tuple[int, np.ndarray]) -> tuple[np.ndarray, float]:
    """Convert Gradio (sample_rate, ndarray) to mono 16 kHz float32 WITHOUT peak-normalizing loudness."""
    sr, data = audio_tuple
    arr = np.asarray(data)

    if np.issubdtype(arr.dtype, np.integer):
        max_val = float(np.iinfo(arr.dtype).max)
        arr = arr.astype(np.float32) / max_val
    else:
        arr = arr.astype(np.float32)

    if arr.ndim > 1:
        arr = np.mean(arr, axis=-1, dtype=np.float32)

    if sr != TARGET_SR and len(arr) > 0:
        g = math.gcd(int(sr), TARGET_SR)
        arr = resample_poly(arr.astype(np.float64), TARGET_SR // g, int(sr) // g).astype(np.float32)

    duration = len(arr) / float(TARGET_SR)
    return arr, duration


def strip_prosody_tags(text: str) -> str:
    stripped = TAG_REGEX.sub(" ", text)
    stripped = re.sub(r"\s+", " ", stripped).strip()
    return re.sub(r"\s+([,.;:!?])", r"\1", stripped)


def extract_detected_tags(text: str) -> list[str]:
    found = []
    for m in TAG_REGEX.finditer(text):
        tok = m.group(0)
        if not tok.startswith("[/") and not tok.startswith("</"):
            name = re.sub(r"[\[\]<>]", "", tok)
            if name not in found:
                found.append(name)
    return found


def render_colorized_html(text: str, tags: list[str], audio_sec: float, latency_sec: float) -> str:
    if not text.strip():
        return '<div style="padding:16px;color:#94a3b8;">No speech detected. Try speaking closer to the mic.</div>'

    escaped = html.escape(text)
    for tok in ALL_TAGS:
        tag_name = re.sub(r"[\[\]<>/]", "", tok)
        color = TAG_COLORS.get(tag_name, "#64748b")
        esc_tok = html.escape(tok)
        pill = (
            f'<span style="display:inline-block;padding:2px 7px;margin:0 2px;border-radius:6px;'
            f'font-family:ui-monospace,monospace;font-size:13px;font-weight:700;'
            f'background:{color}22;color:{color};border:1px solid {color}66;">{esc_tok}</span>'
        )
        escaped = escaped.replace(esc_tok, pill)

    tag_summary = (
        " ".join(
            f'<span style="display:inline-block;padding:2px 9px;border-radius:999px;font-size:12px;'
            f'font-weight:600;background:{TAG_COLORS.get(t, "#64748b")}22;'
            f'color:{TAG_COLORS.get(t, "#64748b")};border:1px solid {TAG_COLORS.get(t, "#64748b")}55;">{t}</span>'
            for t in tags
        )
        if tags
        else '<span style="color:#94a3b8;font-size:12px;">neutral (untagged)</span>'
    )

    return f"""
    <div style="background:#0f172a;color:#f1f5f9;padding:20px;border-radius:12px;border:1px solid #334155;">
      <div style="font-size:18px;line-height:1.8;margin-bottom:14px;">{escaped}</div>
      <div style="display:flex;flex-wrap:wrap;gap:8px;align-items:center;justify-content:space-between;
                  border-top:1px solid #1e293b;padding-top:12px;font-size:12px;color:#94a3b8;">
        <div><b>Detected Prosody:</b> {tag_summary}</div>
        <div>Audio: <b>{audio_sec:.2f}s</b> · Inference: <b>{latency_sec:.2f}s</b> ({DEVICE.upper()})</div>
      </div>
    </div>
    """


@gpu_decorator
def transcribe_voice(audio_tuple: Optional[tuple[int, np.ndarray]]):
    if audio_tuple is None:
        empty = '<div style="padding:16px;color:#94a3b8;">Record from your microphone, upload audio, or click a sample below.</div>'
        return empty, "", ""

    wav, dur = preprocess_gradio_audio(audio_tuple)
    if dur < 0.15:
        empty = '<div style="padding:16px;color:#94a3b8;">Clip too short — speak for at least 1 second.</div>'
        return empty, "", ""

    t0 = time.perf_counter()
    inputs = PROCESSOR(wav, sampling_rate=TARGET_SR, return_tensors="pt")
    model_dtype = next(MODEL.parameters()).dtype
    input_features = inputs.input_features.to(device=MODEL.device, dtype=model_dtype)

    with torch.no_grad():
        pred_ids = MODEL.generate(
            input_features,
            max_new_tokens=256,
            language="en",
            task="transcribe",
            repetition_penalty=1.1,
        )
    tagged = PROCESSOR.batch_decode(pred_ids, skip_special_tokens=True)[0].strip()
    latency = time.perf_counter() - t0

    plain = strip_prosody_tags(tagged)
    tags = extract_detected_tags(tagged)
    styled = render_colorized_html(tagged, tags, dur, latency)
    return styled, tagged, plain


def compare_llm_responses(
    tagged_text: str,
    plain_text: str,
    prompt_profile: str,
    api_base_url: str,
    api_key: str,
    model_name: str,
) -> tuple[str, str]:
    if not tagged_text.strip():
        return "Transcribe an audio clip first.", "Transcribe an audio clip first."
    if not api_key.strip():
        return (
            "Enter an OpenRouter / OpenAI API key above to compare live LLM replies.",
            "Enter an OpenRouter / OpenAI API key above to compare live LLM replies.",
        )

    url = api_base_url.strip().rstrip("/") + "/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key.strip()}",
        "Content-Type": "application/json",
    }

    def _call(messages: list[dict[str, str]]) -> str:
        resp = httpx.post(url, json={"model": model_name.strip(), "messages": messages}, headers=headers, timeout=45.0)
        resp.raise_for_status()
        return str(resp.json()["choices"][0]["message"]["content"])

    try:
        plain_reply = _call([{"role": "user", "content": plain_text}])
        prosody_reply = _call(
            [
                {"role": "system", "content": LLM_PROMPTS[prompt_profile]},
                {"role": "user", "content": tagged_text},
            ]
        )
        return plain_reply, prosody_reply
    except Exception as exc:
        err = f"API error: {exc}"
        return err, err


_TB_PARAMS = inspect.signature(gr.Textbox.__init__).parameters
_COPY_KW = (
    {"buttons": ["copy"]}
    if "buttons" in _TB_PARAMS
    else ({"show_copy_button": True} if "show_copy_button" in _TB_PARAMS else {})
)

with gr.Blocks(title="ProsodyXQC — Prosody-Aware STT") as demo:
    gr.Markdown(
        """
        # 🎙️ ProsodyXQC — Prosody-Aware Speech-to-Text for LLM Dictation
        Record directly from your **Chromebook, Mac, Windows, or phone microphone**, upload audio, or click one of the built-in samples below.
        Try speaking **normally**, **whispering**, sounding **frustrated/excited/urgent**, or **stressing a specific word**!

        *Powered by [`zalmaytech/prosodyxqc-whisper-large-v3-turbo`](https://huggingface.co/zalmaytech/prosodyxqc-whisper-large-v3-turbo) (Transformers + ZeroGPU) · [GitHub](https://github.com/zkarimi22/prosodyxqc)*
        """
    )

    with gr.Row():
        with gr.Column(scale=1):
            audio_input = gr.Audio(
                sources=["microphone", "upload"],
                type="numpy",
                label="Speak or Upload Audio",
            )
            transcribe_btn = gr.Button("Transcribe with Prosody", variant="primary")
        with gr.Column(scale=2):
            styled_output = gr.HTML(
                value='<div style="padding:20px;border-radius:12px;background:#0f172a;color:#94a3b8;">Your colorized prosody transcript will appear here...</div>',
                label="Prosody-Aware Transcript",
            )

    if DEMO_EXAMPLES:
        gr.Examples(
            examples=DEMO_EXAMPLES,
            inputs=[audio_input],
            outputs=[styled_output],
            label="Click a Sample Clip to Test Instantly (then click Transcribe)",
            cache_examples=False,
        )

    with gr.Row():
        tagged_box = gr.Textbox(
            label="Prosody-Tagged Output (Copy & Paste into ChatGPT / Claude / Gemini)",
            lines=3,
            **_COPY_KW,
        )
        plain_box = gr.Textbox(
            label="Plain STT Equivalent (Tags Stripped)",
            lines=3,
            **_COPY_KW,
        )

    with gr.Accordion("📋 Downstream LLM System Prompt (Copy into ChatGPT / Claude / Gemini)", open=False):
        prompt_selector = gr.Radio(
            choices=list(LLM_PROMPTS.keys()),
            value="Standard (Recommended)",
            label="Prompt Profile",
        )
        prompt_box = gr.Textbox(
            value=LLM_PROMPTS["Standard (Recommended)"],
            lines=6,
            label="System Prompt",
            **_COPY_KW,
        )
        prompt_selector.change(lambda k: LLM_PROMPTS[k], inputs=prompt_selector, outputs=prompt_box)

    with gr.Accordion("⚡ Optional: Side-by-Side LLM Comparison (Plain STT vs ProsodyXQC)", open=False):
        gr.Markdown("Paste an OpenRouter or OpenAI API key (never stored) to compare how an LLM replies to plain text vs your prosody-tagged voice.")
        with gr.Row():
            api_base = gr.Textbox(value="https://openrouter.ai/api/v1", label="OpenAI-Compatible Base URL")
            model_name = gr.Textbox(value="openai/gpt-4o-mini", label="Model ID")
            api_key = gr.Textbox(type="password", label="API Key (Session Only)")
        compare_btn = gr.Button("Compare LLM Replies Side-by-Side", variant="secondary")
        with gr.Row():
            plain_llm_out = gr.Markdown(label="LLM Reply to Plain STT")
            prosody_llm_out = gr.Markdown(label="LLM Reply to ProsodyXQC")

    transcribe_btn.click(
        fn=transcribe_voice,
        inputs=[audio_input],
        outputs=[styled_output, tagged_box, plain_box],
    )
    audio_input.stop_recording(
        fn=transcribe_voice,
        inputs=[audio_input],
        outputs=[styled_output, tagged_box, plain_box],
    )
    compare_btn.click(
        fn=compare_llm_responses,
        inputs=[tagged_box, plain_box, prompt_selector, api_base, api_key, model_name],
        outputs=[plain_llm_out, prosody_llm_out],
    )

if __name__ == "__main__":
    launch_params = inspect.signature(demo.launch).parameters
    if "theme" in launch_params:
        demo.launch(theme=gr.themes.Soft())
    else:
        demo.launch()
