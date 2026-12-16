"""Python helpers for formatting ProsodyXQC transcripts into downstream LLM prompts."""

from __future__ import annotations

from typing import Literal

PROMPT_PROFILES: dict[str, str] = {
    "minimal": (
        "User transcripts include vocal delivery tags ([whisper]/[calm]/[loud]/[shout], "
        "[excited]/[frustrated]/[angry]/[sad]/[urgent], <emphasis>word</emphasis>); "
        "untagged text is neutral. Adapt urgency, empathy, and word-stress interpretation "
        "naturally without quoting the tags."
    ),
    "standard": (
        "The user is speaking via Prosody-Aware Speech-to-Text. Inline tags indicate how the user spoke:\n"
        "- Volume/intensity: [whisper], [calm], [loud], [shout]\n"
        "- Emotion/affect: [excited], [frustrated], [angry], [sad], [urgent]\n"
        "- Word stress: <emphasis>word</emphasis> (the specific word the user stressed for clarity/contrast)\n"
        "Untagged speech is neutral. Use these cues to match tone, prioritize urgent issues, "
        "de-escalate frustration with direct solutions, respect <emphasis> disambiguation, and "
        "match quiet/discreet context on [whisper]. Respond naturally without explicitly quoting "
        "the raw tag syntax unless asked."
    ),
    "coding": (
        "You are a senior software engineering assistant receiving live voice dictation from ProsodyXQC "
        "(Prosody-Aware STT). Inline prosody tags preserve the developer's vocal delivery:\n"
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


def get_system_prompt(profile: Literal["minimal", "standard", "coding"] | str = "standard") -> str:
    if profile not in PROMPT_PROFILES:
        raise ValueError(f"Unknown prompt profile {profile!r}. Choose from {list(PROMPT_PROFILES)}")
    return PROMPT_PROFILES[profile]


def format_chat_payload(
    tagged_transcript: str,
    profile: str = "standard",
    extra_system_instructions: str = "",
) -> list[dict[str, str]]:
    """Return a provider-agnostic chat messages list ready for OpenAI/Anthropic/Gemini/Ollama."""
    sys_text = get_system_prompt(profile)
    if extra_system_instructions.strip():
        sys_text = f"{sys_text}\n\n{extra_system_instructions.strip()}"
    return [
        {"role": "system", "content": sys_text},
        {"role": "user", "content": tagged_transcript.strip()},
    ]
