"""Tests for downstream LLM prompt templates and message formatting."""

from prosodyxqc.inference.prompts import PROMPT_PROFILES, format_chat_payload, get_system_prompt


def test_prompt_profiles_exist():
    for profile in ("minimal", "standard", "coding"):
        text = get_system_prompt(profile)
        assert "[whisper]" in text
        assert "<emphasis>" in text


def test_format_chat_payload():
    msgs = format_chat_payload(
        "[loud][urgent] Stop the migration! [/urgent][/loud]",
        profile="coding",
        extra_system_instructions="Be concise.",
    )
    assert len(msgs) == 2
    assert msgs[0]["role"] == "system"
    assert "Be concise." in msgs[0]["content"]
    assert msgs[1]["role"] == "user"
    assert "[urgent]" in msgs[1]["content"]
