# ProsodyXQC Pre-Fine-Tuning Baseline: Pure Acoustic DSP Splicer

## Headline Metrics

| Metric | Value |
| :--- | :---: |
| Samples Evaluated | 26 |
| **Plain WER** (tags stripped) | **0.00%** |
| **Normalized WER** (lower, no punct) | **0.00%** |
| **Tag Micro-F1** (P / R / F1) | 0.585 / 0.554 / **0.569** |
| **Tag Macro-F1** (supported classes) | **0.252** |
| Intensity F1 (`whisper/calm/loud/shout`) | 0.571 |
| Emotion F1 (`excited/frustrated/angry/sad/urgent`) | 0.138 |
| Word Emphasis F1 (`<emphasis>`) | 0.407 |
| Mean Span Boundary IoU | 0.645 |
| Neutral Hallucination Rate (2 neutral clips) | **100.00%** |
| Tag Grammar Validity Rate | **100.00%** |

## Per-Tag Breakdown

| Tag | Support | Predicted | TP | Precision | Recall | F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `whisper` | 2 | 1 | 1 | 1.000 | 0.500 | **0.667** |
| `calm` | 3 | 0 | 0 | 0.000 | 0.000 | **0.000** |
| `loud` | 6 | 7 | 5 | 0.714 | 0.833 | **0.769** |
| `shout` | 2 | 0 | 0 | 0.000 | 0.000 | **0.000** |
| `excited` | 4 | 0 | 0 | 0.000 | 0.000 | **0.000** |
| `frustrated` | 4 | 0 | 0 | 0.000 | 0.000 | **0.000** |
| `angry` | 4 | 0 | 0 | 0.000 | 0.000 | **0.000** |
| `sad` | 3 | 1 | 0 | 0.000 | 0.000 | **0.000** |
| `urgent` | 3 | 10 | 2 | 0.200 | 0.667 | **0.308** |
| `emphasis` | 25 | 34 | 23 | 0.676 | 0.920 | **0.780** |
