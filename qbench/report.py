"""Turn per-variant result files into one Markdown report and an SVG chart.

Every speedup is relative to the baseline variant at the same batch size, and every accuracy
change comes with a paired McNemar p-value, so the report never shows a speedup without its cost.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence

from .stats import mcnemar


def load_results(directory: Path) -> list[dict[str, Any]]:
    results = [json.loads(p.read_text()) for p in sorted(directory.glob("*.json")) if p.name != "serve.json"]
    if not results:
        raise FileNotFoundError(f"no result files in {directory}")
    return results


def baseline_of(results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    baselines = [r for r in results if r["variant"].get("baseline")]
    if len(baselines) != 1:
        raise ValueError(f"expected exactly one baseline result, found {len(baselines)}")
    return baselines[0]


def p50_by_batch(result: dict[str, Any]) -> dict[int, float]:
    return {row["batch_size"]: row["output_tokens_per_s"]["p50"] for row in result["throughput"]}


def speedups(result: dict[str, Any], baseline: dict[str, Any]) -> dict[int, float]:
    mine, base = p50_by_batch(result), p50_by_batch(baseline)
    return {b: mine[b] / base[b] for b in mine if b in base and base[b] > 0}


def _gb(n: int | None) -> str:
    return "n/a" if n is None else f"{n / 1e9:.2f}"


def _p(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def order(results: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Baseline first, then by bits descending, then by name."""
    return sorted(results, key=lambda r: (not r["variant"].get("baseline"), -r["variant"]["bits"], r["variant"]["name"]))


def markdown(results: Sequence[dict[str, Any]], serve: dict[str, Any] | None = None) -> str:
    results = order(results)
    base = baseline_of(results)
    batches = [row["batch_size"] for row in base["throughput"]]
    env = base["environment"]
    s = base["settings"]
    lines = [
        "## Throughput (output tokens/s, p50 of "
        f"{s['repeats']} runs, {s['output_tokens']} tokens per request)",
        "",
        "| Variant | Format | Bits | Weights (GB) | " + " | ".join(f"batch {b}" for b in batches) + " |",
        "|---|---|---|---|" + "---|" * len(batches),
    ]
    for r in results:
        tps, up = p50_by_batch(r), speedups(r, base)
        cells = [f"{tps[b]:,.0f} ({up[b]:.2f}×)" for b in batches]
        v = r["variant"]
        lines.append(f"| {v['name']} | {v['format']} | {v['bits']} | {_gb(r.get('weights_bytes'))} | " + " | ".join(cells) + " |")

    lines += [
        "",
        f"## Quality (GSM8K test, n = {base['quality']['n']}, greedy, same questions for every variant)",
        "",
        "| Variant | Accuracy | 95% CI | Δ vs baseline | Fixed | Broke | McNemar p |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in results:
        q = r["quality"]
        lo, hi = q["wilson95"]
        if r is base:
            delta = fixed = broke = p = "—"
        else:
            cmp = mcnemar(base["quality"]["per_question"], q["per_question"])
            delta = f"{cmp.accuracy_delta * 100:+.1f} pts"
            fixed, broke, p = str(cmp.only_candidate_right), str(cmp.only_baseline_right), _p(cmp.p_value)
        lines.append(f"| {r['variant']['name']} | {q['accuracy'] * 100:.1f}% | {lo * 100:.1f}–{hi * 100:.1f}% | {delta} | {fixed} | {broke} | {p} |")

    if serve:
        lines += [
            "",
            f"## Serving (`vllm serve`, streaming, {serve['settings']['requests']} requests per level, "
            f"{serve['settings']['output_tokens']} output tokens each)",
            "",
            "| Variant | Concurrency | Output tok/s | TTFT p50 / p99 (ms) | TPOT p50 / p99 (ms) | e2e p50 / p99 (ms) |",
            "|---|---|---|---|---|---|",
        ]
        for v in serve["variants"]:
            for lvl in v["levels"]:
                lines.append(
                    f"| {v['variant']} | {lvl['concurrency']} | {lvl['output_tokens_per_s']:,.0f} | "
                    f"{lvl['ttft_ms']['p50']:,.0f} / {lvl['ttft_ms']['p99']:,.0f} | "
                    f"{lvl['tpot_ms']['p50']:.1f} / {lvl['tpot_ms']['p99']:.1f} | "
                    f"{lvl['e2e_ms']['p50']:,.0f} / {lvl['e2e_ms']['p99']:,.0f} |"
                )

    lines += [
        "",
        f"Machine: {env['machine']}, {env['os']}. vLLM {env['vllm']}, vllm-metal {env['vllm_metal']}, "
        f"MLX {env['mlx']}, Python {env['python']}.",
    ]
    return "\n".join(lines) + "\n"


def svg_chart(results: Sequence[dict[str, Any]], width: int = 720, height: int = 360) -> str:
    """Grouped bars: speedup over the baseline at each batch size, with a 1.0x reference line.

    Speedup, not raw tokens/s, because the interesting result (big wins at batch 1, losses at
    large batches) is invisible on an absolute scale where batch 1 bars are tiny. No dependencies.
    """
    results = order(results)
    base = baseline_of(results)
    batches = [row["batch_size"] for row in base["throughput"]]
    ups = {r["variant"]["name"]: speedups(r, base) for r in results}
    peak = max(2.0, max(max(u.values()) for u in ups.values()))
    peak = math.ceil(peak * 2) / 2  # round up to the next 0.5x
    colors = ["#5b6b7f", "#2f7ed8", "#7cb5ec", "#0b8a5f", "#59c08f", "#c77d21", "#e4a951"]
    left, right, top, bottom = 56, 16, 24, 72
    plot_w, plot_h = width - left - right, height - top - bottom
    group_w = plot_w / len(batches)
    bar_w = group_w * 0.8 / len(results)

    def y(value: float) -> float:
        return top + plot_h - plot_h * value / peak

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
        'font-family="-apple-system, Helvetica, Arial, sans-serif" font-size="12">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
    ]
    steps = int(peak / 0.5)
    for i in range(steps + 1):
        value = i * 0.5
        out.append(f'<line x1="{left}" x2="{width - right}" y1="{y(value):.1f}" y2="{y(value):.1f}" stroke="#e5e7eb"/>')
        out.append(f'<text x="{left - 6}" y="{y(value) + 4:.1f}" text-anchor="end" fill="#4b5563">{value:.1f}×</text>')
    for gi, batch in enumerate(batches):
        x0 = left + gi * group_w + group_w * 0.1
        for vi, r in enumerate(results):
            v = ups[r["variant"]["name"]][batch]
            x = x0 + vi * bar_w
            out.append(
                f'<rect x="{x:.1f}" y="{y(v):.1f}" width="{bar_w - 1:.1f}" height="{y(0) - y(v):.1f}" '
                f'fill="{colors[vi % len(colors)]}"><title>{r["variant"]["name"]} batch {batch}: {v:.2f}×</title></rect>'
            )
        out.append(f'<text x="{left + gi * group_w + group_w / 2:.1f}" y="{top + plot_h + 16}" text-anchor="middle" fill="#111827">batch {batch}</text>')
    out.append(f'<line x1="{left}" x2="{width - right}" y1="{y(1):.1f}" y2="{y(1):.1f}" stroke="#111827" stroke-dasharray="4 3"/>')
    out.append(f'<text x="14" y="{top + plot_h / 2}" transform="rotate(-90 14 {top + plot_h / 2})" text-anchor="middle" fill="#111827">speedup vs {base["variant"]["name"]} (output tokens/s)</text>')
    lx = left
    for vi, r in enumerate(results):
        ly = height - 22
        out.append(f'<rect x="{lx}" y="{ly - 10}" width="10" height="10" fill="{colors[vi % len(colors)]}"/>')
        label = r["variant"]["name"]
        out.append(f'<text x="{lx + 14}" y="{ly}" fill="#111827">{label}</text>')
        lx += 22 + 7 * len(label)
    out.append("</svg>")
    return "\n".join(out) + "\n"
