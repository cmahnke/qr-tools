#!/usr/bin/env python3
"""Convert JSON test report to an HTML page with images."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def rate_color(rate: float) -> str:
    if rate >= 0.8:
        return "#22c55e"
    elif rate >= 0.5:
        return "#eab308"
    return "#ef4444"


def rate_bar(rate: float) -> str:
    color = rate_color(rate)
    pct = int(rate * 100)
    return f'<div class="bar"><div class="bar-fill" style="width:{pct}%;background:{color}"></div><span class="bar-label">{pct}%</span></div>'


def generate_html(report: dict) -> str:
    variants = report.get("variants", [])
    scenarios = report.get("scenarios", [])
    scenario_totals = report.get("scenario_totals", {})
    results = report.get("results", [])
    total = report.get("total", 0)
    scanned = report.get("scanned", 0)
    rate = report.get("rate", 0)

    # Scenario summary rows
    scenario_rows = ""
    for sc in scenarios:
        st = scenario_totals.get(sc, {})
        r = st.get("rate", 0)
        s = st.get("scanned", 0)
        t = st.get("total", 0)
        scenario_rows += f"""
        <tr>
            <td class="name">{sc}</td>
            <td>{s}/{t}</td>
            <td>{rate_bar(r)}</td>
        </tr>"""

    # Variant summary rows
    variant_rows = ""
    for v in variants:
        opts = v["options"]
        opt_parts = []
        if "ec" in opts:
            opt_parts.append(f'EC={opts["ec"]}')
        if "mode" in opts:
            opt_parts.append(f'mode={opts["mode"]}')
        if "scale" in opts:
            opt_parts.append(f'scale={opts["scale"]}')
        if "keep_color" in opts:
            opt_parts.append("keep_color")
        if "mirror" in opts:
            opt_parts.append("mirror")
        opt_str = " ".join(opt_parts) if opt_parts else "defaults"

        variant_rows += f"""
        <tr>
            <td class="name">{v['name']}</td>
            <td class="options">{opt_str}</td>
            <td>{v['scanned']}/{v['total']}</td>
            <td>{rate_bar(v['rate'])}</td>
        </tr>"""

    # Detailed results with images
    result_rows = ""
    for r in results:
        opts = r.get("options", {})
        opt_parts = []
        if "ec" in opts:
            opt_parts.append(f'EC={opts["ec"]}')
        if "mode" in opts:
            opt_parts.append(f'mode={opts["mode"]}')
        if "scale" in opts:
            opt_parts.append(f'scale={opts["scale"]}')
        if "keep_color" in opts:
            opt_parts.append("keep_color")
        if "mirror" in opts:
            opt_parts.append("mirror")
        opt_str = " ".join(opt_parts) if opt_parts else "defaults"

        status = "PASS" if r["scans"] else "FAIL"
        status_class = "pass" if r["scans"] else "fail"
        content = r.get("content", "")
        if len(content) > 30:
            content = content[:27] + "..."

        result_rows += f"""
        <tr>
            <td class="name">{r['variant']}</td>
            <td class="options">{opt_str}</td>
            <td class="name">{r['scenario']}</td>
            <td><span class="status {status_class}">{status}</span></td>
            <td class="content">{content}</td>
            <td class="img-cell"><a href="{r['raw']}" target="_blank"><img src="{r['raw']}" class="thumb" loading="lazy"></a></td>
            <td class="img-cell"><a href="{r['file']}" target="_blank"><img src="{r['file']}" class="thumb" loading="lazy"></a></td>
        </tr>"""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Dithered QR - Real-World Test Report</title>
<style>
  :root {{ --bg: #0f172a; --card: #1e293b; --text: #e2e8f0; --muted: #94a3b8; --border: #334155; }}
  * {{ margin: 0; padding: 0; box-sizing: border-box; }}
  body {{ font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); padding: 2rem; max-width: 1400px; margin: 0 auto; }}
  h1 {{ font-size: 1.5rem; margin-bottom: 0.5rem; }}
  h2 {{ font-size: 1.1rem; margin: 1.5rem 0 0.8rem; }}
  .subtitle {{ color: var(--muted); margin-bottom: 2rem; }}
  .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 1rem; margin-bottom: 2rem; }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 1.2rem; }}
  .card h3 {{ color: var(--muted); font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 0.3rem; }}
  .card .value {{ font-size: 1.8rem; font-weight: 700; }}
  table {{ width: 100%; border-collapse: collapse; background: var(--card); border: 1px solid var(--border); border-radius: 8px; overflow: hidden; margin-bottom: 2rem; }}
  th {{ background: #0f172a; text-align: left; padding: 0.7rem 1rem; font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); position: sticky; top: 0; }}
  td {{ padding: 0.5rem 1rem; border-top: 1px solid var(--border); }}
  .name {{ font-weight: 600; white-space: nowrap; }}
  .options {{ color: var(--muted); font-size: 0.85rem; }}
  .content {{ color: var(--muted); font-size: 0.8rem; max-width: 200px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }}
  .bar {{ position: relative; width: 120px; height: 20px; background: #0f172a; border-radius: 4px; overflow: hidden; }}
  .bar-fill {{ height: 100%; transition: width 0.3s; }}
  .bar-label {{ position: absolute; right: 6px; top: 50%; transform: translateY(-50%); font-size: 0.7rem; font-weight: 600; }}
  .status {{ padding: 2px 8px; border-radius: 4px; font-size: 0.75rem; font-weight: 600; }}
  .pass {{ background: #166534; color: #86efac; }}
  .fail {{ background: #991b1b; color: #fca5a5; }}
  .img-cell {{ text-align: center; }}
  .thumb {{ width: 80px; height: 80px; object-fit: contain; border-radius: 4px; background: #fff; padding: 2px; }}
  a {{ color: inherit; text-decoration: none; }}
  .filter-bar {{ display: flex; gap: 0.5rem; margin-bottom: 1rem; flex-wrap: wrap; }}
  .filter-btn {{ padding: 0.4rem 0.8rem; border: 1px solid var(--border); border-radius: 6px; background: var(--card); color: var(--text); cursor: pointer; font-size: 0.8rem; }}
  .filter-btn:hover, .filter-btn.active {{ background: #3b82f6; border-color: #3b82f6; }}
</style>
</head>
<body>
<h1>Dithered QR - Real-World Test Report</h1>
<p class="subtitle">Scanning dithered QR codes under simulated smartphone-photo conditions</p>

<div class="cards">
  <div class="card"><h3>Total Tests</h3><div class="value">{total}</div></div>
  <div class="card"><h3>Scanned</h3><div class="value">{scanned}</div></div>
  <div class="card"><h3>Overall Rate</h3><div class="value" style="color:{rate_color(rate)}">{rate*100:.0f}%</div></div>
  <div class="card"><h3>Scenarios</h3><div class="value">{len(scenarios)}</div></div>
</div>

<h2>Per-Scenario Summary</h2>
<table>
  <thead><tr><th>Scenario</th><th>Pass/Total</th><th>Rate</th></tr></thead>
  <tbody>{scenario_rows}</tbody>
</table>

<h2>Per-Variant Summary</h2>
<table>
  <thead><tr><th>Variant</th><th>Options</th><th>Pass/Total</th><th>Rate</th></tr></thead>
  <tbody>{variant_rows}</tbody>
</table>

<h2>Detailed Results</h2>
<div class="filter-bar">
  <button class="filter-btn active" onclick="filterTable('all')">All</button>
  <button class="filter-btn" onclick="filterTable('pass')">Passed</button>
  <button class="filter-btn" onclick="filterTable('fail')">Failed</button>
</div>
<table id="results-table">
  <thead><tr><th>Variant</th><th>Options</th><th>Scenario</th><th>Status</th><th>Content</th><th>Original</th><th>Processed</th></tr></thead>
  <tbody>{result_rows}</tbody>
</table>

<script>
function filterTable(filter) {{
  const rows = document.querySelectorAll('#results-table tbody tr');
  rows.forEach(row => {{
    if (filter === 'all') {{
      row.style.display = '';
    }} else if (filter === 'pass') {{
      row.style.display = row.querySelector('.pass') ? '' : 'none';
    }} else if (filter === 'fail') {{
      row.style.display = row.querySelector('.fail') ? '' : 'none';
    }}
  }});
  document.querySelectorAll('.filter-btn').forEach(btn => btn.classList.remove('active'));
  event.target.classList.add('active');
}}
</script>
</body>
</html>"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="JSON report path")
    parser.add_argument("-o", "--output", default="index.html", help="HTML output path")
    args = parser.parse_args()

    report = json.loads(Path(args.input).read_text())
    html = generate_html(report)
    Path(args.output).write_text(html)
    print(f"HTML report written to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
