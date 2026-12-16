# ProsodyXQC Inline Tag Schema Specification (v1.0)

## 1. Design Principles

1. **Zero Overhead on Neutral Speech**: Ordinary conversational dictation emits **no tags**. Tags appear only when vocal delivery meaningfully deviates from neutral speech (or when `[calm]` contrasts with an adjacent high-intensity segment). This keeps token count low and enables an explicit **Neutral Hallucination Rate** benchmark.
2. **Atomic Tokenizer Registration**: All 20 open/close tags are registered as atomic special tokens (`AddedToken(..., normalized=False)`), ensuring each tag consumes exactly **1 token** instead of 3–4 BPE subwords and preventing partial-tag generation errors.
3. **Orthogonal Dimensions**: Intensity, emotion, and word-level emphasis are independent axes that compose cleanly.

## 2. Canonical Tag Vocabulary (20 Atomic Tokens)

| Dimension | Open Token | Close Token | Acoustic / Paralinguistic Trigger |
| :--- | :--- | :--- | :--- |
| **Intensity** | `[whisper]` | `[/whisper]` | ≤ -10 dB relative RMS + high spectral flatness (breathy / unvoiced) |
| **Intensity** | `[calm]` | `[/calm]` | Measured, low-variance delivery; emitted explicitly when contrasting with loud/emotional segments |
| **Intensity** | `[loud]` | `[/loud]` | +5 to +10 dB relative RMS, elevated vocal effort |
| **Intensity** | `[shout]` | `[/shout]` | > +10 dB relative RMS, strong 1–4 kHz effort tilt + F0 elevation |
| **Emotion** | `[excited]` | `[/excited]` | High positive arousal, wide pitch excursions, brisk tempo |
| **Emotion** | `[frustrated]` | `[/frustrated]` | Exasperated, tense, annoyed delivery (high utility for coding/LLM dictation) |
| **Emotion** | `[angry]` | `[/angry]` | Strong hostility/anger, harsh glottal effort, sharp F0 bursts |
| **Emotion** | `[sad]` | `[/sad]` | Low arousal, subdued pitch contour, slower speaking rate |
| **Emotion** | `[urgent]` | `[/urgent]` | High-stakes, hurried tempo (> +20% WPM), crisp phrasing |
| **Stress** | `<emphasis>` | `</emphasis>` | Localized word-level prominence (F0 spike + RMS peak + duration lengthening) |

## 3. Grammar & Nesting Rules

- **Mutual Exclusivity**: At most **one** Intensity tag and **one** Emotion tag may be open at any point in time.
- **Canonical Nesting Order**:
  ```
  [intensity][emotion] ... <emphasis>word</emphasis> ... [/emotion][/intensity]
  ```
- **Closing Order Tolerance**:
  - Training targets use strict LIFO nesting: `[loud][frustrated] why is the webhook still failing?! [/frustrated][/loud]`
  - The parser (`parse_tagged_text(..., strict_lifo=False)`) also tolerates parallel FIFO closing (`[loud][frustrated] ... [/loud][/frustrated]`) so human-authored prompts and edge-case generations never crash downstream parsers.
- **No Empty Spans**: Empty tags (`[loud][/loud]`) are invalid and rejected by the validator.
- **Word Emphasis Scope**: `<emphasis>` wraps 1–3 stressed words and must never wrap an intensity or emotion tag.

## 4. Examples

- **Neutral dictation (untagged)**:
  `Please summarize the quarterly revenue numbers in a markdown table.`
- **Contrastive intensity + emotion**:
  `[calm] I told you to check the deployment logs, [/calm] [loud][frustrated] why is the webhook still failing?! [/frustrated][/loud]`
- **Word-level stress for disambiguation**:
  `Do not edit the staging config, update <emphasis>production</emphasis> right now.`
- **Whispered brainstorming**:
  `[whisper] Hey, keep this quiet, what if we rewrite the parser in Rust over the weekend? [/whisper]`
- **Urgent incident escalation**:
  `[loud][urgent] Stop the migration immediately, <emphasis>drop</emphasis> table is running on primary! [/urgent][/loud]`
