import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
from adapters import LIBRARIES

ROOT = Path(__file__).parent
ACCENT, NEUTRAL, INK, MUTED = "#257de0", "#b4b4b4", "#191919", "#666666"
METRICS = {
    "train_clips_per_s": lambda r: r["batch"] / r["train"]["seconds"],
    "train_compiled_clips_per_s": lambda r: r["batch"] / r["train_compiled"]["seconds"],
    "trainer_clips_per_s": lambda r: r["batch"] / r["fit"]["seconds"],
    "train_peak_gb": lambda r: r["train"]["peak_gb"],
    "train_compiled_peak_gb": lambda r: r["train_compiled"]["peak_gb"],
    "plan_1_s": lambda r: r["plan"]["1"]["seconds"],
    "plan_50_s": lambda r: r["plan"]["50"]["seconds"],
    "plan_compiled_1_s": lambda r: r["plan_compiled"]["1"]["seconds"],
    "plan_compiled_50_s": lambda r: r["plan_compiled"]["50"]["seconds"],
    "plan_50_peak_gb": lambda r: r["plan"]["50"]["peak_gb"],
}
LABELS = {"lightly": "lightly (smaller predictor)"}
MISSING = {"trainer_clips_per_s": "no trainer", "plan_50_s": "not supported"}
PANELS = {
    "train_clips_per_s": "Training step, clips/s (higher is better)",
    "trainer_clips_per_s": "Library's own trainer, clips/s (higher is better)",
    "plan_1_s": "One CEM plan, seconds (lower is better)",
    "plan_50_s": "50 CEM plans, seconds (lower is better)",
}


def load(runs):
    rounds = defaultdict(list)
    for path in sorted(runs.glob("*.json")):
        result = json.loads(path.read_text())
        rounds[result["lib"]].append(result)
    return rounds


def summarize(rounds):
    rows = []
    for lib in LIBRARIES:
        results = rounds.get(lib, [])
        if not results:
            continue
        row = {
            "library": lib,
            "rounds": len(results),
            "params_m": round(results[0]["params_m"], 2),
            "gflops_per_clip": round(results[0]["gflops_per_clip"], 2),
        }
        for name, metric in METRICS.items():
            try:
                values = [metric(r) for r in results]
            except KeyError:
                values = []
            row[name] = f"{statistics.median(values):.4g}" if values else ""
            row[f"{name}_min"] = f"{min(values):.4g}" if values else ""
            row[f"{name}_max"] = f"{max(values):.4g}" if values else ""
        rows.append(row)
    return rows


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def plot(rows, path):
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.4), facecolor="white")
    for ax, (metric, title) in zip(axes.flat, PANELS.items()):
        shown = rows[::-1]
        for y, row in enumerate(shown):
            if not row[metric]:
                ax.text(0, y, f"  {MISSING[metric]}", va="center", color=MUTED, fontsize=9)
                continue
            value = float(row[metric])
            color = ACCENT if row["library"] == "torch-world" else NEUTRAL
            ax.barh(y, value, height=0.56, color=color)
            ax.text(value, y, f"  {value:#.3g}".rstrip("."), va="center", color=INK, fontsize=9)
        ax.set_yticks(range(len(shown)), [LABELS.get(r["library"], r["library"]) for r in shown], color=INK, fontsize=9)
        ax.set_ylim(-0.6, len(shown) - 0.4)
        ax.set_title(title, loc="left", fontsize=10, color=INK)
        ax.margins(x=0.14)
        ax.set_xlim(left=0)
        ax.tick_params(axis="x", colors=MUTED, labelsize=8)
        ax.tick_params(length=0)
        ax.spines[["top", "right", "bottom"]].set_visible(False)
        ax.spines["left"].set_color("#d9d9d9")
    fig.tight_layout(h_pad=2, w_pad=2)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument("--out", type=Path, default=ROOT)
    args = parser.parse_args()
    rows = summarize(load(args.runs))
    if not rows:
        raise SystemExit(f"no runs in {args.runs}: run `python run.py grid` first")
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "results.csv", rows)
    plot(rows, args.out / "figures" / "efficiency.png")
    print((args.out / "results.csv").read_text())


if __name__ == "__main__":
    main()
