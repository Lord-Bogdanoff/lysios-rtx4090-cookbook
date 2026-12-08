#!/usr/bin/env python3
"""Render a publication figure from measured stock and optimized Qwen4 benchmarks.

Usage: python render_public_benchmarks.py measurements.json lysios-benchmarks.png
Requires Matplotlib. The default PNG is 1920 × 1080. SVG and PDF also work.

The input has an optional ISO date (date: "YYYY-MM-DD") and these public suites:

  humaneval: total, base_passed, plus_passed, decode_tok_s, end_to_end_tok_s
  mbpp:      total, base_passed, plus_passed, decode_tok_s, end_to_end_tok_s
  math500:   total, correct,                 decode_tok_s, end_to_end_tok_s

The stock_comparison object requires title, scope, baseline_label,
improved_label, baseline_s, improved_s, baseline_passed, improved_passed,
and total. Scope should identify the measurement protocol and any material
differences between the two runs.

Every speed is the arithmetic mean across per-prompt rates. Decode is
(completion tokens - 1) / decode seconds. End to end is completion tokens /
(time to first token + decode seconds). Coding base and plus share generations.
"""

import argparse
import json
import math
import textwrap
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle


BACKGROUND = "#0B111C"
PANEL = "#101A2A"
BORDER = "#2A3952"
FOREGROUND = "#F5F8FD"
SECONDARY = "#C3CEE0"
MUTED = "#9DB0C9"
ACCENT = "#7DE4F2"
QUALITY = "#A3AEFF"
TRACK = "#293952"
FONT = "DejaVu Sans"


def read_measurements(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("measurements must be a JSON object")
    run_date = date.fromisoformat(data["date"]) if "date" in data else None

    suites = []
    for key, labels, counts in (
        ("humaneval", ("HumanEval", "HumanEval+"), ("base_passed", "plus_passed")),
        ("mbpp", ("MBPP base", "MBPP+"), ("base_passed", "plus_passed")),
        ("math500", ("MATH-500",), ("correct",)),
    ):
        suite = data.get(key)
        if not isinstance(suite, dict):
            raise ValueError(f"missing measured suite: {key}")
        total = suite.get("total")
        if type(total) is not int or total <= 0:
            raise ValueError(f"{key}.total must be a positive integer")

        scores = []
        for label, field in zip(labels, counts):
            passed = suite.get(field)
            if type(passed) is not int or not 0 <= passed <= total:
                raise ValueError(f"{key}.{field} must be an integer between 0 and total")
            scores.append((label, passed))
        if len(scores) == 2 and scores[1][1] > scores[0][1]:
            raise ValueError(f"{key} extended passes cannot exceed base passes")

        rates = []
        for field in ("decode_tok_s", "end_to_end_tok_s"):
            speed = suite.get(field)
            if type(speed) not in (int, float) or not 0 < speed < math.inf:
                raise ValueError(f"{key}.{field} must be a measured positive number")
            rates.append(speed)
        suites.append((total, scores, rates))
    comparison = data.get("stock_comparison")
    if not isinstance(comparison, dict):
        raise ValueError("stock_comparison must contain measured task timings")
    for field in ("title", "scope", "baseline_label", "improved_label"):
        value = comparison.get(field)
        if not isinstance(value, str) or not value.strip() or "\n" in value or "\r" in value:
            raise ValueError(f"stock_comparison.{field} must be a nonempty single line")
    for field in ("baseline_s", "improved_s"):
        value = comparison.get(field)
        if type(value) not in (int, float) or not 0 < value < math.inf:
            raise ValueError(f"stock_comparison.{field} must be a measured positive number")
    total = comparison.get("total")
    if type(total) is not int or total <= 0:
        raise ValueError("stock_comparison.total must be a positive integer")
    for field in ("baseline_passed", "improved_passed"):
        value = comparison.get(field)
        if type(value) is not int or not 0 <= value <= total:
            raise ValueError(f"stock_comparison.{field} must be an integer between 0 and total")
    return run_date, suites, comparison


def render(run_date, suites, comparison, output, dpi):
    figure, canvas = plt.subplots(figsize=(12, 6.75), facecolor=BACKGROUND)
    figure.subplots_adjust(left=0, bottom=0, right=1, top=1)
    canvas.set(xlim=(0, 1), ylim=(0, 1))
    canvas.set_axis_off()

    def text(x, y, value, size, *, color=FOREGROUND, weight="normal", align="left"):
        canvas.text(x, y, value, color=color, fontsize=size, fontfamily=FONT,
                    fontweight=weight, ha=align, va="center", zorder=5)

    def rule(x0, x1, y, color=BORDER):
        canvas.plot((x0, x1), (y, y), color=color, linewidth=0.7, zorder=2)

    table_bottom = 0.158
    table_height = 0.342

    def table_y(y):
        return table_bottom + (y - 0.229) * table_height / 0.531

    canvas.add_patch(FancyBboxPatch((0.058, table_bottom), 0.884, table_height,
                                    boxstyle="round,pad=0,rounding_size=0.014",
                                    facecolor=PANEL, edgecolor=BORDER, linewidth=0.8))
    canvas.add_patch(Rectangle((0.059, 0.966), 0.050, 0.005, color=ACCENT, linewidth=0))
    text(0.058, 0.911, "Qwen4-35B-A3B on one RTX 4090", 34, weight="bold")
    text(0.060, 0.849, "Lysios optimized  ·  UD-IQ4_XS  ·  native Windows  ·  24 GB VRAM",
         15, color=SECONDARY)
    if run_date is not None:
        stamp = f"{run_date.strftime('%b')} {run_date.day}, {run_date.year}"
        text(0.942, 0.849, stamp, 11, color=MUTED, align="right")

    add_stock_comparison(canvas, text, comparison)

    text(0.080, table_y(0.716), "PUBLIC BENCHMARK SCORES", 11.5, color=QUALITY, weight="bold")
    text(0.609, table_y(0.716), "MEAN SINGLE-STREAM THROUGHPUT", 11.5, color=ACCENT, weight="bold")
    text(0.080, table_y(0.669), "Benchmark", 10.5, color=SECONDARY, weight="bold")
    text(0.443, table_y(0.669), "Accuracy", 10.5, color=SECONDARY, weight="bold", align="right")
    text(0.546, table_y(0.669), "Passed", 10.5, color=SECONDARY, weight="bold", align="right")
    text(0.730, table_y(0.669), "Decode tok/s", 10.5, color=SECONDARY, weight="bold", align="right")
    text(0.915, table_y(0.669), "End-to-end tok/s", 10.5, color=SECONDARY, weight="bold", align="right")
    rule(0.080, 0.917, table_y(0.643))
    canvas.plot((0.576, 0.576), (table_y(0.253), table_y(0.728)), color=BORDER, linewidth=0.7, zorder=2)

    row_centers = ((0.600, 0.541), (0.449, 0.390), (0.291,))
    for (total, scores, rates), centers in zip(suites, row_centers):
        for (label, passed), position in zip(scores, centers):
            y = table_y(position)
            proportion = passed / total
            text(0.080, y, label, 13.5, weight="bold")
            canvas.add_patch(Rectangle((0.230, y - 0.004), 0.108, 0.008, color=TRACK, linewidth=0))
            if passed:
                canvas.add_patch(Rectangle((0.230, y - 0.004), 0.108 * proportion, 0.008,
                                           color=QUALITY, linewidth=0))
            text(0.443, y, f"{proportion:.2%}", 14, weight="bold", align="right")
            text(0.546, y, f"{passed:,}/{total:,}", 11.5, color=SECONDARY, align="right")

        group_center = table_y(sum(centers) / len(centers))
        text(0.730, group_center, f"{rates[0]:,.1f}", 18, color=ACCENT, weight="bold", align="right")
        text(0.915, group_center, f"{rates[1]:,.1f}", 16.5, weight="bold", align="right")

    rule(0.080, 0.917, table_y(0.496))
    rule(0.080, 0.917, table_y(0.344))
    text(0.060, 0.116, "One request at a time  ·  Public-suite speeds average the per-request rates",
         12.5, color=FOREGROUND, weight="bold")
    text(0.060, 0.077,
         "Decode excludes the first token and its wait. End-to-end includes prompt processing and generation.",
         10.8, color=SECONDARY)
    text(0.060, 0.043,
         "Reasoning tokens count toward speed. Each base/extended pair uses the same answers.",
         10.8, color=SECONDARY)

    figure.savefig(output, dpi=dpi, facecolor=BACKGROUND)
    plt.close(figure)


def seconds_label(value):
    return f"{value:,.2f}" if value < 100 else f"{value:,.1f}"


def add_stock_comparison(canvas, text, item):
    canvas.add_patch(FancyBboxPatch((0.058, 0.522), 0.884, 0.286,
                                   boxstyle="round,pad=0,rounding_size=0.014",
                                   facecolor="#142640", edgecolor=BORDER, linewidth=0.8))
    text(0.080, 0.779, "END-TO-END TASK TIME", 11.5, color=ACCENT, weight="bold")
    text(0.080, 0.740, item["title"], 16.5, weight="bold")
    canvas.plot((0.080, 0.917), (0.710, 0.710), color=BORDER, linewidth=0.8, zorder=2)
    canvas.plot((0.696, 0.696), (0.593, 0.698), color=BORDER, linewidth=0.8, zorder=2)

    for prefix, x, color in (("baseline", 0.080, FOREGROUND), ("improved", 0.398, ACCENT)):
        label = item[f"{prefix}_label"]
        text(x, 0.687, label, 11.5, color=SECONDARY, weight="bold")
        text(x, 0.647, f'{seconds_label(item[f"{prefix}_s"])} s', 24, color=color, weight="bold")
        text(x, 0.609, f'{item[f"{prefix}_passed"]:,}/{item["total"]:,} correct', 11.5, color=SECONDARY)

    percent = (1 - item["improved_s"] / item["baseline_s"]) * 100
    if percent == 0:
        text(0.914, 0.650, "Same time", 23, color=FOREGROUND, weight="bold", align="right")
    else:
        magnitude = "<0.1%" if abs(percent) < 0.1 else f"{abs(percent):.1f}%"
        color = ACCENT if percent > 0 else FOREGROUND
        text(0.914, 0.657, magnitude, 29, color=color, weight="bold", align="right")
        text(0.914, 0.604, "less time" if percent > 0 else "more time", 12, color=color, align="right")

    lines = textwrap.wrap(item["scope"], width=127, break_long_words=False, break_on_hyphens=False)
    if len(lines) > 2:
        raise ValueError("shorten stock_comparison.scope to fit on two lines")
    for row, line in enumerate(lines):
        text(0.080, 0.563 - row * 0.024, line, 9.5, color=SECONDARY)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("measurements", type=Path, help="JSON with all three measured suites")
    parser.add_argument("output", type=Path, help="output .png, .svg, or .pdf file")
    parser.add_argument("--dpi", type=int, default=160, help="PNG resolution, default 160 dpi")
    args = parser.parse_args()
    if args.output.suffix.lower() not in (".png", ".svg", ".pdf"):
        parser.error("output extension must be .png, .svg, or .pdf")
    if args.dpi <= 0:
        parser.error("DPI must be positive")
    try:
        run_date, suites, comparison = read_measurements(args.measurements)
        render(run_date, suites, comparison, args.output, args.dpi)
    except (ValueError, OSError, TypeError) as error:
        parser.exit(1, f"benchmark figure: {error}\n")


if __name__ == "__main__":
    main()
