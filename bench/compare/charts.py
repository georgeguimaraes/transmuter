"""Writes the two SVG charts of guides/benchmarks.md from the result files.

Usage: python3 bench/compare/charts.py
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "bench/compare/results"
ASSETS = ROOT / "guides/assets"
FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"

LIGHT = {"bg": "#ffffff", "t1": "#191919", "t2": "#666666", "grid": "#e5e5e5", "other": "#b3b3b3",
         "s1": "#257de0", "s2": "#f47230", "s3": "#00b894", "s4": "#f2a600"}
DARK = {"bg": "#191919", "t1": "#efefef", "t2": "#9c9c9c", "grid": "#333333", "other": "#5c5c5c",
        "s1": "#338ced", "s2": "#e76624", "s3": "#00a888", "s4": "#d28e05"}


def rules(c):
    return " ".join(
        [f".bg {{ fill: {c['bg']}; }} .ring {{ stroke: {c['bg']}; }} .grid {{ stroke: {c['grid']}; }}"]
        + [f".{k} {{ fill: {c[k]}; }}" for k in ("t1", "t2", "other")]
        + [f".l{i} {{ stroke: {c[f's{i}']}; }} .f{i} {{ fill: {c[f's{i}']}; }}" for i in range(1, 5)]
    )


STYLE = f"<style>\n{rules(LIGHT)}\n@media (prefers-color-scheme: dark) {{ {rules(DARK)} }}\n</style>"


def svg(width, height, title, body):
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" font-family="{FONT}" role="img">\n'
        f"<title>{title}</title>\n{STYLE}\n<rect class=\"bg\" width=\"{width}\" height=\"{height}\" rx=\"8\"/>\n{body}\n</svg>\n"
    )


def text(x, y, content, cls="t1", size=12, anchor="start", weight="normal"):
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" class="{cls}" font-size="{size}" '
        f'text-anchor="{anchor}" font-weight="{weight}">{content}</text>'
    )


def cuda_chart():
    records = json.loads((RESULTS / "cuda_rtx3060.json").read_text())["records"]
    rates = ["4", "8", "16", "inf"]
    series = [
        ("tm-paged-64", "Transmuter, paged KV (PR #13)", 1),
        ("vllm", "vLLM", 3),
        ("mistralrs-32", "mistral.rs, 32 sequences", 4),
        ("tm-main-28", "Transmuter, contiguous KV", 2),
    ]
    values = {}
    for label, _, _ in series:
        by_rate = {
            r["request_rate"]: r["output_throughput"]
            for r in records
            if r["label"] == label and r.get("status") == "ok" and r.get("max_concurrency") == 64
        }
        values[label] = [by_rate[rate] for rate in rates]

    width, height = 720, 380
    left, right, top, bottom = 64, 250, 56, 52
    plot_w, plot_h = width - left - right, height - top - bottom
    y_max = 4000

    def x_at(i):
        return left + plot_w * i / (len(rates) - 1)

    def y_at(v):
        return top + plot_h * (1 - v / y_max)

    parts = [
        text(left, 24, "Output tokens per second on an RTX 3060, Qwen3-0.6B fp16", size=15, weight="600"),
        text(left, 42, "ShareGPT prompts, 256 output tokens, at most 64 requests in flight", "t2"),
    ]
    for v in range(0, y_max + 1, 1000):
        parts.append(f'<line x1="{left}" x2="{left + plot_w}" y1="{y_at(v):.1f}" y2="{y_at(v):.1f}" class="grid" stroke-width="1"/>')
        parts.append(text(left - 8, y_at(v) + 4, f"{v:,}", "t2", 11, "end"))
    for i, rate in enumerate(rates):
        parts.append(text(x_at(i), top + plot_h + 20, "unlimited" if rate == "inf" else rate, "t2", 11, "middle"))
    parts.append(text(left + plot_w / 2, height - 8, "Request rate (requests per second)", "t2", 12, "middle"))

    ends = []
    for label, name, cls in series:
        points = " ".join(f"{x_at(i):.1f},{y_at(v):.1f}" for i, v in enumerate(values[label]))
        parts.append(f'<polyline points="{points}" class="l{cls}" fill="none" stroke-width="2" stroke-linejoin="round"/>')
        for i, v in enumerate(values[label]):
            parts.append(f'<circle cx="{x_at(i):.1f}" cy="{y_at(v):.1f}" r="4" class="f{cls} ring" stroke-width="2"/>')
        ends.append((y_at(values[label][-1]), name, values[label][-1]))

    # The end labels keep at least 16 px between them.
    ends.sort()
    placed = []
    for y, name, v in ends:
        if placed and y - placed[-1] < 16:
            y = placed[-1] + 16
        placed.append(y)
        parts.append(text(x_at(len(rates) - 1) + 12, y + 4, f"{name}: {v:,.0f}", "t1", 12))

    return svg(width, height, "Output tokens per second against the request rate on an RTX 3060", "\n".join(parts))


def mac_chart():
    results = {r["id"]: r for r in json.loads((RESULTS / "mac_m2_pro.json").read_text())["results"]}
    groups = [
        ("fp16", [
            ("transmuter_fp16_k1", "Transmuter, decode_steps 1"),
            ("transmuter_fp16_k8", "Transmuter, decode_steps 8"),
            ("candle_f16", "candle"),
            ("mistralrs_f16", "mistral.rs"),
        ]),
        ("4-bit: ONNX q4f16 for Transmuter, GGUF Q4_K_M for the others", [
            ("transmuter_q4f16_k1", "Transmuter, decode_steps 1"),
            ("transmuter_q4f16_k8", "Transmuter, decode_steps 8"),
            ("candle_gguf_Q4_K_M", "candle"),
            ("mistralrs_gguf_Q4_K_M", "mistral.rs"),
        ]),
    ]

    width, bar_h, gap = 720, 18, 8
    left, right, top = 200, 64, 56
    plot_w = width - left - right
    x_max = 150
    parts = [
        text(16, 24, "Decode tokens per second on an Apple M2 Pro, Qwen3-0.6B, one stream", size=15, weight="600"),
        text(16, 42, "Median of 3 runs, 256 new tokens", "t2"),
    ]
    y = top + 8
    for heading, rows in groups:
        y += 14
        parts.append(text(16, y, heading, "t2", 12, weight="600"))
        y += 10
        for result_id, name in rows:
            v = results[result_id]["decode_tok_s"]["median"]
            w = plot_w * v / x_max
            cls = "f1" if result_id.startswith("transmuter") else "other"
            parts.append(text(left - 10, y + bar_h - 5, name, "t1", 12, "end"))
            parts.append(
                f'<path d="M{left},{y} h{w - 4:.1f} a4,4 0 0 1 4,4 v{bar_h - 8} a4,4 0 0 1 -4,4 h{-(w - 4):.1f} z" class="{cls}" style="stroke: none"/>'
            )
            parts.append(text(left + w + 6, y + bar_h - 5, f"{v:.1f}", "t1", 12))
            y += bar_h + gap
        y += 6
    return svg(width, int(y + 8), "Decode tokens per second on an Apple M2 Pro", "\n".join(parts))


if __name__ == "__main__":
    (ASSETS / "bench_cuda_throughput.svg").write_text(cuda_chart())
    (ASSETS / "bench_mac_decode.svg").write_text(mac_chart())
