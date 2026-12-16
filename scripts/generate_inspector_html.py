#!/usr/bin/env python3
"""Generate a self-contained HTML dataset & prosody tag inspector (`reports/inspector.html`)."""

from __future__ import annotations

import html
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prosodyxqc.schema.tags import ALL_SPECIAL_TOKENS
from prosodyxqc.training.dataset import load_jsonl_manifest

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


def colorize_tagged(text: str) -> str:
    escaped = html.escape(text)
    for tok in ALL_SPECIAL_TOKENS:
        tag = re.sub(r"[\[\]<>/]", "", tok)
        color = TAG_COLORS.get(tag, "#6b7280")
        esc_tok = html.escape(tok)
        badge = f'<span class="tag-pill" style="background:{color}22;color:{color};border:1px solid {color}55">{esc_tok}</span>'
        escaped = escaped.replace(esc_tok, badge)
    return escaped


def main() -> None:
    manifest_path = ROOT / "data" / "processed" / "manifest.jsonl"
    audit_path = ROOT / "reports" / "dataset_audit.json"
    out_html = ROOT / "reports" / "inspector.html"

    records = load_jsonl_manifest(manifest_path)
    audit = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.exists() else {}

    rows_html = []
    for r in records:
        audio_rel = f"../{r['audio_path']}"
        feats = r.get("acoustic_features") or {}
        rms = feats.get("rms_dbfs", "—")
        f0 = feats.get("f0_median_hz", "—")
        flat = feats.get("spectral_flatness", "—")
        split = html.escape(str(r.get("split", "")))
        source = html.escape(str(r.get("source", "")))
        rid = html.escape(str(r.get("id", "")))
        dur = r.get("duration_sec", 0.0)
        tagged_html = colorize_tagged(str(r.get("tagged_text", "")))
        rows_html.append(
            f"""
            <tr data-split="{split}" data-source="{source}" data-text="{html.escape(str(r.get('tagged_text', '')).lower())}">
              <td><code>{rid}</code><br><span class="meta">{source} · {split} · {dur}s</span></td>
              <td class="transcript">{tagged_html}</td>
              <td class="meta">RMS: {rms} dBFS<br>F0: {f0} Hz<br>Flat: {flat}</td>
              <td><audio controls preload="none" src="{html.escape(audio_rel)}"></audio></td>
            </tr>
            """
        )

    tag_badges = " ".join(
        f'<span class="stat-chip" style="border-color:{TAG_COLORS.get(k, "#999")}"><b>{k}</b>: {v}</span>'
        for k, v in (audit.get("tag_counts") or {}).items()
    )

    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>ProsodyXQC Dataset Inspector</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: #0f172a; color: #e2e8f0; margin: 0; padding: 24px; }}
  h1 {{ margin: 0 0 8px 0; font-size: 24px; }}
  .summary {{ background: #1e293b; padding: 16px; border-radius: 10px; margin-bottom: 18px; }}
  .stat-chip {{ display: inline-block; padding: 4px 10px; margin: 4px 6px 4px 0; border-radius: 999px; border: 1px solid #475569; font-size: 13px; background: #0f172a; }}
  .controls {{ display: flex; gap: 12px; margin-bottom: 16px; flex-wrap: wrap; }}
  input, select {{ background: #1e293b; color: #e2e8f0; border: 1px solid #334155; padding: 8px 12px; border-radius: 8px; font-size: 14px; }}
  table {{ width: 100%; border-collapse: collapse; background: #1e293b; border-radius: 10px; overflow: hidden; }}
  th, td {{ padding: 12px; border-bottom: 1px solid #334155; text-align: left; vertical-align: top; }}
  th {{ background: #0f172a; font-size: 13px; text-transform: uppercase; letter-spacing: .04em; color: #94a3b8; }}
  .transcript {{ font-size: 15px; line-height: 1.6; max-width: 620px; }}
  .tag-pill {{ padding: 2px 6px; border-radius: 5px; font-family: monospace; font-size: 12px; font-weight: 600; }}
  .meta {{ font-size: 12px; color: #94a3b8; white-space: nowrap; }}
  audio {{ height: 34px; width: 230px; }}
</style>
</head>
<body>
  <h1>ProsodyXQC — Dataset &amp; Prosody Tag Inspector</h1>
  <div class="summary">
    <div><b>Total Samples:</b> {audit.get("total_samples", len(records))} &nbsp;|&nbsp;
         <b>Valid Schema:</b> {audit.get("valid_samples", len(records))}/{audit.get("total_samples", len(records))} &nbsp;|&nbsp;
         <b>Neutral Untagged:</b> {audit.get("neutral_untagged_samples", 0)} ({round(audit.get("neutral_ratio", 0)*100, 1)}%) &nbsp;|&nbsp;
         <b>Total Duration:</b> {round(audit.get("total_duration_sec", 0)/60, 2)} min</div>
    <div style="margin-top:10px">{tag_badges}</div>
  </div>
  <div class="controls">
    <input id="q" type="text" placeholder="Search text or tag (e.g. [frustrated], emphasis)..." oninput="filterRows()" style="min-width:300px" />
    <select id="split" onchange="filterRows()">
      <option value="">All Splits</option>
      <option value="train">train</option>
      <option value="val">val</option>
      <option value="test">test</option>
    </select>
    <select id="source" onchange="filterRows()">
      <option value="">All Sources</option>
      <option value="ylacombe/expresso">ylacombe/expresso</option>
      <option value="openslr/librispeech_asr">openslr/librispeech_asr</option>
      <option value="synthetic_edge_tts">synthetic_edge_tts</option>
      <option value="synthetic_contrastive">synthetic_contrastive</option>
      <option value="packed_contrastive">packed_contrastive</option>
    </select>
  </div>
  <table>
    <thead><tr><th>Sample</th><th>Prosody-Tagged Transcript</th><th>Acoustics</th><th>Audio</th></tr></thead>
    <tbody id="tbody">
      {"".join(rows_html)}
    </tbody>
  </table>
<script>
function filterRows() {{
  const q = document.getElementById('q').value.toLowerCase();
  const sp = document.getElementById('split').value;
  const src = document.getElementById('source').value;
  for (const tr of document.querySelectorAll('#tbody tr')) {{
    const okQ = !q || tr.dataset.text.includes(q);
    const okS = !sp || tr.dataset.split === sp;
    const okSrc = !src || tr.dataset.source === src;
    tr.style.display = (okQ && okS && okSrc) ? '' : 'none';
  }}
}}
</script>
</body>
</html>
"""
    out_html.write_text(page, encoding="utf-8")
    print(f"Inspector written to {out_html} ({len(records)} rows)")


if __name__ == "__main__":
    main()
