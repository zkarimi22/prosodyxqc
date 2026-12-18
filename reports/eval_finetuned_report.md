# ProsodyXQC Benchmark (test_predictions_finetuned.jsonl)

## Headline Metrics

| Metric | Value |
| :--- | :---: |
| Samples Evaluated | 348 |
| **Plain WER** (tags stripped) | **3.35%** |
| **Normalized WER** (lower, no punct) | **1.51%** |
| **Tag Micro-F1** (P / R / F1) | 0.872 / 0.713 / **0.785** |
| **Tag Macro-F1** (supported classes) | **0.837** |
| Intensity F1 (`whisper/calm/loud/shout`) | 0.538 |
| Emotion F1 (`excited/frustrated/angry/sad/urgent`) | 0.948 |
| Word Emphasis F1 (`<emphasis>`) | 0.341 |
| Mean Span Boundary IoU | 0.826 |
| Neutral Hallucination Rate (109 neutral clips) | **3.67%** |
| Tag Grammar Validity Rate | **100.00%** |

## Per-Tag Breakdown

| Tag | Support | Predicted | TP | Precision | Recall | F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `whisper` | 1 | 1 | 1 | 1.000 | 1.000 | **1.000** |
| `calm` | 18 | 25 | 7 | 0.280 | 0.389 | **0.326** |
| `loud` | 16 | 13 | 11 | 0.846 | 0.688 | **0.759** |
| `shout` | 2 | 2 | 2 | 1.000 | 1.000 | **1.000** |
| `excited` | 73 | 72 | 72 | 1.000 | 0.986 | **0.993** |
| `frustrated` | 106 | 105 | 101 | 0.962 | 0.953 | **0.957** |
| `angry` | 2 | 2 | 2 | 1.000 | 1.000 | **1.000** |
| `sad` | 40 | 38 | 33 | 0.868 | 0.825 | **0.846** |
| `urgent` | 4 | 3 | 3 | 1.000 | 0.750 | **0.857** |
| `emphasis` | 216 | 130 | 109 | 0.839 | 0.505 | **0.630** |
