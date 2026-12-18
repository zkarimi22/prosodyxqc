"""ProsodyXQC — Editorial / Minimalist Gradio Web App for Hugging Face Spaces.

Uses Hugging Face `transformers` (`WhisperForConditionalGeneration` + `WhisperProcessor`)
with ZeroGPU (`@spaces.GPU`) so all 20 registered atomic prosody tokens (IDs 51866..51885)
are decoded losslessly. Designed with a clean monochrome paper-and-ink aesthetic.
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

# Restrained editorial semantic palette (text, background, border) — zero neon/purple slop
TAG_STYLES: dict[str, tuple[str, str, str]] = {
    "whisper": ("#52525B", "#F4F4F5", "#D4D4D8"),
    "calm": ("#115E59", "#F0FDFA", "#99F6E4"),
    "loud": ("#92400E", "#FFFBEB", "#FCD34D"),
    "shout": ("#991B1B", "#FEF2F2", "#FCA5A5"),
    "excited": ("#166534", "#F0FDF4", "#86EFAC"),
    "frustrated": ("#9A3412", "#FFF7ED", "#FDBA74"),
    "angry": ("#991B1B", "#FEF2F2", "#FCA5A5"),
    "sad": ("#334155", "#F8FAFC", "#CBD5E1"),
    "urgent": ("#B91C1C", "#FEF2F2", "#FECACA"),
    "emphasis": ("#111111", "#FEF3C7", "#D97706"),
}

ALL_TAGS = [
    "[whisper]", "[/whisper]", "[calm]", "[/calm]", "[loud]", "[/loud]", "[shout]", "[/shout]",
    "[excited]", "[/excited]", "[frustrated]", "[/frustrated]", "[angry]", "[/angry]",
    "[sad]", "[/sad]", "[urgent]", "[/urgent]", "<emphasis>", "</emphasis>",
]
TAG_REGEX = re.compile("|".join(re.escape(t) for t in sorted(ALL_TAGS, key=len, reverse=True)))
EMPHASIS_SPAN_REGEX = re.compile(r"&lt;emphasis&gt;(.*?)&lt;/emphasis&gt;")

LLM_PROMPTS = {
    "Standard": (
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

CUSTOM_CSS = """
:root {
  --bg-page: #FAFAFA;
  --bg-card: #FFFFFF;
  --border-hairline: #E5E5E5;
  --border-strong: #D4D4D4;
  --ink-primary: #111111;
  --ink-secondary: #525252;
  --ink-muted: #737373;
  --font-sans: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  --font-mono: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
}

body, .gradio-container {
  background: var(--bg-page) !important;
  color: var(--ink-primary) !important;
  font-family: var(--font-sans) !important;
}

.gradio-container {
  max-width: 980px !important;
  margin: 0 auto !important;
  padding: 28px 20px 56px 20px !important;
}

/* Remove heavy Gradio shadows and round AI-card chrome */
.block, .panel, .gr-box, .gr-panel, .gr-form, .accordion {
  background: var(--bg-card) !important;
  border: 1px solid var(--border-hairline) !important;
  border-radius: 8px !important;
  box-shadow: none !important;
}

/* Primary button: crisp solid black */
button.primary, .primary {
  background: #111111 !important;
  color: #FFFFFF !important;
  border: 1px solid #111111 !important;
  border-radius: 6px !important;
  font-weight: 500 !important;
  letter-spacing: -0.01em !important;
  box-shadow: none !important;
}
button.primary:hover, .primary:hover {
  background: #262626 !important;
  border-color: #262626 !important;
}

button.secondary, .secondary {
  background: #FFFFFF !important;
  color: #111111 !important;
  border: 1px solid #D4D4D4 !important;
  border-radius: 6px !important;
  font-weight: 500 !important;
  box-shadow: none !important;
}
button.secondary:hover, .secondary:hover {
  background: #F5F5F5 !important;
}

textarea, input[type="text"], input[type="password"] {
  background: #FFFFFF !important;
  color: #111111 !important;
  border: 1px solid #E5E5E5 !important;
  border-radius: 6px !important;
  font-family: var(--font-mono) !important;
  font-size: 13px !important;
}

label span {
  font-size: 12px !important;
  font-weight: 500 !important;
  color: var(--ink-secondary) !important;
  letter-spacing: 0.01em !important;
}

/* Unified featured-clip + compact audio waveform card */
.media-card {
  background: #FFFFFF !important;
  border: 1px solid var(--border-hairline) !important;
  border-radius: 8px !important;
  overflow: hidden !important;
  padding: 0 !important;
  gap: 0 !important;
}
.media-card > .block,
.media-card .gr-box,
.media-card .block {
  border: none !important;
  border-radius: 0 !important;
  margin: 0 !important;
  padding: 0 !important;
  background: transparent !important;
}
.media-card .audio-compact {
  border-top: 1px solid var(--border-hairline) !important;
  padding: 10px 12px 6px 12px !important;
}
.media-card .audio-compact [data-testid="waveform-Audio Input"],
.media-card .audio-compact .waveform-container,
.media-card .audio-compact canvas,
.media-card .audio-compact wave {
  max-height: 44px !important;
  height: 44px !important;
}
.media-card .audio-compact .controls {
  padding-top: 4px !important;
  padding-bottom: 2px !important;
}
.media-card .transcribe-wrap {
  padding: 8px 12px 12px 12px !important;
}

footer {
  display: none !important;
}
"""

# Load globally at startup per Hugging Face ZeroGPU best practice
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32

print(f"[ProsodyXQC Space] Loading {REPO_ID} on {DEVICE} ({DTYPE})...")
PROCESSOR = WhisperProcessor.from_pretrained(REPO_ID)
MODEL = WhisperForConditionalGeneration.from_pretrained(REPO_ID, torch_dtype=DTYPE).to(DEVICE)
MODEL.eval()
print(f"[ProsodyXQC Space] Ready! Vocab size: {len(PROCESSOR.tokenizer)}")


EXAMPLE_SPECS = [
    ("xQc prompting his AI agent (angry / loud)", "data/processed/audio/samples/xqc_agent_rant.wav"),
    ("Contrastive: calm -> loud + frustrated", "data/processed/audio/synthetic/syn_contrast_01.wav"),
    ("Excited (Expresso human speech)", "data/processed/audio/expresso/ex01_happy_00001.wav"),
    ("Sad (Expresso human speech)", "data/processed/audio/expresso/ex01_sad_00001.wav"),
    ("Shout + Urgent (incident escalation)", "data/processed/audio/synthetic/syn_shout_01.wav"),
]


def _fetch_demo_examples() -> tuple[list[list[str]], list[str]]:
    ex_dir = Path("/tmp/prosodyxqc_examples")
    ex_dir.mkdir(parents=True, exist_ok=True)
    base_url = "https://raw.githubusercontent.com/zkarimi22/prosodyxqc/main/"
    examples: list[list[str]] = []
    labels: list[str] = []
    for label, rel_path in EXAMPLE_SPECS:
        local_p = ex_dir / Path(rel_path).name
        if not local_p.exists():
            try:
                r = httpx.get(base_url + rel_path, timeout=20.0, follow_redirects=True)
                if r.status_code == 200 and len(r.content) > 1000:
                    local_p.write_bytes(r.content)
            except Exception:
                continue
        if local_p.exists():
            examples.append([str(local_p)])
            labels.append(label)
    return examples, labels


DEMO_EXAMPLES, DEMO_LABELS = _fetch_demo_examples()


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


_PROFANITY_REGEX = re.compile(r"(f)uck([a-z]*)", flags=re.IGNORECASE)


def censor_profanity(text: str) -> str:
    """Mask f-word variants (e.g. fuck -> f@$k, fucking -> f@$king) while preserving tags & emphasis."""
    return _PROFANITY_REGEX.sub(lambda m: f"{m.group(1)}@$k{m.group(2)}", text)


def extract_detected_tags(text: str) -> list[str]:
    found = []
    for m in TAG_REGEX.finditer(text):
        tok = m.group(0)
        if not tok.startswith("[/") and not tok.startswith("</"):
            name = re.sub(r"[\[\]<>]", "", tok)
            if name not in found:
                found.append(name)
    return found


def _empty_sheet(message: str = "Record from your microphone, upload an audio file, or select a sample below.") -> str:
    return (
        '<div style="background:#FFFFFF;border:1px solid #E5E5E5;border-radius:8px;'
        'padding:24px;min-height:176px;display:flex;flex-direction:column;justify-content:space-between;">'
        f'<div style="color:#737373;font-size:15px;line-height:1.6;">{html.escape(message)}</div>'
        '<div style="border-top:1px solid #F0F0F0;padding-top:12px;margin-top:20px;'
        'font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:11px;color:#A3A3A3;'
        'display:flex;justify-content:space-between;">'
        '<span>STATUS: READY</span><span>SCHEMA v1.0 · 20 ATOMIC TOKENS</span></div></div>'
    )


def render_editorial_sheet(text: str, tags: list[str], audio_sec: float, latency_sec: float) -> str:
    if not text.strip():
        return _empty_sheet("No speech detected. Try speaking slightly closer to the microphone.")

    escaped = html.escape(text)

    # Render <emphasis>word</emphasis> as crisp highlighted underlined editorial ink
    escaped = EMPHASIS_SPAN_REGEX.sub(
        r'<span style="font-weight:600;color:#111111;background:#FEF3C7;'
        r'border-bottom:1.5px solid #D97706;padding:1px 4px;border-radius:3px;">\1</span>',
        escaped,
    )

    # Render remaining opening/closing bracket tags as refined monospace tokens
    for tok in ALL_TAGS:
        if "emphasis" in tok:
            continue
        tag_name = re.sub(r"[\[\]<>/]", "", tok)
        fg, bg, bd = TAG_STYLES.get(tag_name, ("#404040", "#F5F5F5", "#D4D4D4"))
        esc_tok = html.escape(tok)
        is_close = tok.startswith("[/")
        opacity = "0.62" if is_close else "1.0"
        pill = (
            f'<span style="display:inline-block;padding:1px 6px;margin:0 2px;border-radius:4px;'
            f'font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12px;font-weight:500;'
            f'color:{fg};background:{bg};border:1px solid {bd};opacity:{opacity};vertical-align:1px;">'
            f'{esc_tok}</span>'
        )
        escaped = escaped.replace(esc_tok, pill)

    if tags:
        tag_chips = " ".join(
            f'<span style="display:inline-block;padding:2px 8px;border-radius:4px;'
            f'font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:11px;font-weight:500;'
            f'color:{TAG_STYLES.get(t, ("#404040", "#F5F5F5", "#D4D4D4"))[0]};'
            f'background:{TAG_STYLES.get(t, ("#404040", "#F5F5F5", "#D4D4D4"))[1]};'
            f'border:1px solid {TAG_STYLES.get(t, ("#404040", "#F5F5F5", "#D4D4D4"))[2]};">{t}</span>'
            for t in tags
        )
    else:
        tag_chips = (
            '<span style="font-family:ui-monospace,SFMono-Regular,Menlo,monospace;'
            'font-size:11px;color:#737373;background:#F5F5F5;border:1px solid #E5E5E5;'
            'padding:2px 8px;border-radius:4px;">neutral</span>'
        )

    return f"""
    <div style="background:#FFFFFF;border:1px solid #E5E5E5;border-radius:8px;padding:24px;min-height:176px;
                display:flex;flex-direction:column;justify-content:space-between;">
      <div style="font-size:18px;line-height:1.75;color:#111111;letter-spacing:-0.01em;">{escaped}</div>
      <div style="display:flex;flex-wrap:wrap;gap:10px;align-items:center;justify-content:space-between;
                  border-top:1px solid #F0F0F0;padding-top:14px;margin-top:20px;">
        <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
          <span style="font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:11px;
                       color:#737373;text-transform:uppercase;letter-spacing:0.04em;margin-right:4px;">Tags</span>
          {tag_chips}
        </div>
        <div style="font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:11px;color:#737373;">
          AUDIO {audio_sec:.2f}s &nbsp;/&nbsp; LATENCY {latency_sec:.2f}s &nbsp;/&nbsp; {DEVICE.upper()}
        </div>
      </div>
    </div>
    """


@gpu_decorator
def transcribe_voice(audio_tuple: Optional[tuple[int, np.ndarray]]):
    if audio_tuple is None:
        return _empty_sheet(), "", ""

    wav, dur = preprocess_gradio_audio(audio_tuple)
    if dur < 0.15:
        return _empty_sheet("Clip too short — speak for at least 1 second."), "", ""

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
    tagged = censor_profanity(tagged)
    latency = time.perf_counter() - t0

    plain = strip_prosody_tags(tagged)
    tags = extract_detected_tags(tagged)
    styled = render_editorial_sheet(tagged, tags, dur, latency)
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
            "Enter an OpenRouter or OpenAI API key to compare responses.",
            "Enter an OpenRouter or OpenAI API key to compare responses.",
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

HEADER_HTML = """
<div style="border-bottom:1px solid #E5E5E5;padding-bottom:20px;margin-bottom:20px;">
  <div style="display:flex;align-items:baseline;justify-content:space-between;flex-wrap:wrap;gap:12px;">
    <div style="display:flex;align-items:baseline;gap:12px;">
      <h1 style="margin:0;font-size:26px;font-weight:600;letter-spacing:-0.03em;color:#111111;">ProsodyXQC</h1>
      <span style="font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12px;color:#737373;">
        v1.0 / whisper-large-v3-turbo-lora
      </span>
    </div>
    <div style="display:flex;gap:16px;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12px;">
      <a href="https://huggingface.co/zalmaytech/prosodyxqc-whisper-large-v3-turbo" target="_blank"
         style="color:#111111;text-decoration:none;border-bottom:1px solid #D4D4D4;">Model Card</a>
      <a href="https://github.com/zkarimi22/prosodyxqc" target="_blank"
         style="color:#111111;text-decoration:none;border-bottom:1px solid #D4D4D4;">GitHub</a>
    </div>
  </div>
  <p style="margin:10px 0 14px 0;font-size:14px;line-height:1.55;color:#525252;max-width:720px;">
    Prosody-aware speech-to-text for LLM dictation. Preserves vocal intensity, emotional affect, and
    word-level stress inline while keeping neutral speech untagged.
  </p>
  <div style="display:flex;flex-wrap:wrap;gap:8px;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:11px;color:#525252;">
    <span style="background:#FFFFFF;border:1px solid #E5E5E5;padding:3px 8px;border-radius:4px;">WER 3.35%</span>
    <span style="background:#FFFFFF;border:1px solid #E5E5E5;padding:3px 8px;border-radius:4px;">EMOTION F1 0.948</span>
    <span style="background:#FFFFFF;border:1px solid #E5E5E5;padding:3px 8px;border-radius:4px;">MACRO F1 0.837</span>
    <span style="background:#FFFFFF;border:1px solid #E5E5E5;padding:3px 8px;border-radius:4px;">GRAMMAR 100%</span>
  </div>
</div>
"""

XQC_THUMB_URL = "https://raw.githubusercontent.com/zkarimi22/prosodyxqc/main/space/assets/xqc-123.png"

XQC_THUMB_HTML = f"""
<div style="position:relative;width:100%;background:#111111;overflow:hidden;">
  <img src="{XQC_THUMB_URL}" alt="xQc agent rant thumbnail"
       style="display:block;width:100%;height:260px;object-fit:contain;background:#0a0a0a;" />
  <div style="display:flex;align-items:center;justify-content:space-between;padding:8px 12px;
              background:#FFFFFF;border-top:1px solid #E5E5E5;">
    <span style="font-size:13px;font-weight:600;color:#111111;letter-spacing:-0.01em;">
      xQc prompting his AI agent
    </span>
    <span style="font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:11px;color:#737373;">
      FEATURED · 28.4s
    </span>
  </div>
</div>
"""

with gr.Blocks(title="ProsodyXQC — Prosody-Aware STT") as demo:
    gr.HTML(HEADER_HTML)

    default_audio = DEMO_EXAMPLES[0][0] if DEMO_EXAMPLES else None

    with gr.Row(equal_height=False):
        with gr.Column(scale=5):
            with gr.Group(elem_classes=["media-card"]):
                gr.HTML(XQC_THUMB_HTML)
                audio_input = gr.Audio(
                    value=default_audio,
                    sources=["microphone", "upload"],
                    type="numpy",
                    show_label=False,
                    elem_classes=["audio-compact"],
                )
                transcribe_btn = gr.Button(
                    "Transcribe",
                    variant="primary",
                    elem_classes=["transcribe-wrap"],
                )
        with gr.Column(scale=7):
            styled_output = gr.HTML(value=_empty_sheet())

    if DEMO_EXAMPLES:
        ex_params = inspect.signature(gr.Examples.__init__).parameters
        ex_kwargs: dict = {}
        if "example_labels" in ex_params:
            ex_kwargs["example_labels"] = DEMO_LABELS
        gr.Examples(
            examples=DEMO_EXAMPLES,
            inputs=[audio_input],
            label="Sample Clips (click one, then click Transcribe)",
            cache_examples=False,
            **ex_kwargs,
        )

    with gr.Row():
        tagged_box = gr.Textbox(
            label="Prosody-Tagged Transcript",
            lines=3,
            **_COPY_KW,
        )
        plain_box = gr.Textbox(
            label="Plain Transcript (Tags Stripped)",
            lines=3,
            **_COPY_KW,
        )

    with gr.Accordion("Downstream LLM System Prompt", open=False):
        prompt_selector = gr.Radio(
            choices=list(LLM_PROMPTS.keys()),
            value="Standard",
            label="Profile",
        )
        prompt_box = gr.Textbox(
            value=LLM_PROMPTS["Standard"],
            lines=6,
            label="System Prompt",
            **_COPY_KW,
        )
        prompt_selector.change(lambda k: LLM_PROMPTS[k], inputs=prompt_selector, outputs=prompt_box)

    with gr.Accordion("Compare Downstream LLM Replies (Optional)", open=False):
        gr.Markdown("Provide an OpenRouter or OpenAI API key (session only, never stored) to compare replies to plain vs prosody-tagged input.")
        with gr.Row():
            api_base = gr.Textbox(value="https://openrouter.ai/api/v1", label="Base URL")
            model_name = gr.Textbox(value="openai/gpt-4o-mini", label="Model")
            api_key = gr.Textbox(type="password", label="API Key")
        compare_btn = gr.Button("Run Side-by-Side Comparison", variant="secondary")
        with gr.Row():
            plain_llm_out = gr.Markdown(label="Plain STT Reply")
            prosody_llm_out = gr.Markdown(label="ProsodyXQC Reply")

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
    launch_kwargs = {}
    if "theme" in launch_params:
        launch_kwargs["theme"] = gr.themes.Monochrome()
    if "css" in launch_params:
        launch_kwargs["css"] = CUSTOM_CSS
    demo.launch(**launch_kwargs)
