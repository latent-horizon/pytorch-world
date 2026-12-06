"""Collect the runs of ``run.py`` into tables and figures.

    python aggregate.py [--runs runs] [--out .]

Writes, next to this file unless ``--out`` says otherwise:
    cells/<task>/<reg>/seed<k>.json     the metrics of every cell, without the model or the latents
    results.json                        pooled success rates with 95% Wilson intervals, and the geometry means
    tables.md                           the results as Markdown tables
    figures/success.png                 planning success on easy and hard goals, every task
    figures/distance_fidelity.png       distance fidelity (Spearman ρ of latent cost against path length)
    figures/latent_maps.png             the two leading principal components of each latent, first seed
    figures/training_<task>.png         prediction loss during training, first seed
"""

import argparse
import json
import shutil
import statistics
from pathlib import Path

import matplotlib
import torch

matplotlib.use("Agg")

from run import BASELINE, LEVELS, REGULARIZERS, SEEDS, TASKS

from torch_world import metrics, plots

ROOT = Path(__file__).parent
GEOMETRY = {"distance_rho": "distance ρ", "position_r2": "position R²", "eff_dim": "eff. dim"}


def load(runs):
    cells = {}
    for path in sorted(runs.glob("*/*/seed*/metrics.json")):
        m = json.loads(path.read_text())
        cells[m["task"], m["reg"], m["seed"]] = m
    return cells


def summarize(cells):
    out = {}
    for task in TASKS:
        for reg in [*REGULARIZERS, BASELINE]:
            seeds = [cells[task, reg, s] for s in SEEDS if (task, reg, s) in cells]
            if not seeds:
                continue
            row = {"seeds": len(seeds)}
            for level in LEVELS:
                rate = metrics.success_rate(
                    torch.tensor([x for m in seeds for x in m["success"][level]], dtype=torch.float)
                )
                row[f"success_{level}"] = {"value": rate.value, "low": rate.low, "high": rate.high, "n": rate.n}
            for key in GEOMETRY:
                values = [m[key] for m in seeds if key in m]
                if values:
                    row[key] = {
                        "mean": statistics.mean(values),
                        "std": statistics.stdev(values) if len(values) > 1 else 0.0,
                    }
            if any("train_minutes" in m for m in seeds):
                row["train_minutes"] = statistics.mean(m["train_minutes"] for m in seeds)
            out.setdefault(task, {})[reg] = row
    return out


def name(reg):
    return "random actions" if reg == BASELINE else REGULARIZERS[reg][0]


def tables(summary):
    regs = [r for r in REGULARIZERS if any(r in summary[t] for t in summary)]
    lines = []
    for task, rows in summary.items():
        lines += [f"### {TASKS[task]['name']}", "", "| | " + " | ".join(name(r) for r in regs) + " | random actions |"]
        lines.append("|---" * (len(regs) + 2) + "|")
        for level in LEVELS:
            cells = [rows[r][f"success_{level}"] for r in [*regs, BASELINE] if r in rows]
            lines.append(f"| success, {level} | " + " | ".join(f"{c['value']:.0%}" for c in cells) + " |")
        for key, label in GEOMETRY.items():
            cells = [rows[r][key] for r in regs if r in rows and key in rows[r]]
            lines.append(f"| {label} | " + " | ".join(f"{c['mean']:.2f} ± {c['std']:.2f}" for c in cells) + " | |")
        lines += [""]
    return "\n".join(lines)


def figures(summary, cells, runs, out):
    out.mkdir(exist_ok=True)
    regs = [r for r in REGULARIZERS if any(r in summary[t] for t in summary)]
    rates = {}
    for task, rows in summary.items():
        for level in LEVELS:
            rates[f"{TASKS[task]['name']}, {level}"] = {
                name(r): metrics.Rate(**rows[r][f"success_{level}"]) for r in [*regs, BASELINE] if r in rows
            }
    plots.bars(rates, xlabel="success rate", baseline="random actions").savefig(
        out / "success.png", dpi=150, bbox_inches="tight"
    )
    fidelity = {
        TASKS[task]["name"]: {name(r): rows[r]["distance_rho"]["mean"] for r in regs if r in rows}
        for task, rows in summary.items()
    }
    plots.bars(fidelity, xlabel="distance fidelity (Spearman ρ)").savefig(
        out / "distance_fidelity.png", dpi=150, bbox_inches="tight"
    )

    seed = SEEDS[0]
    maps, colors, references, notes, best = {}, {}, {}, {}, {}
    for task in summary:
        saved = {r: runs / task / r / f"seed{seed}" / "latents.pt" for r in regs}
        if not all(p.exists() for p in saved.values()):
            continue
        data = {r: torch.load(p) for r, p in saved.items()}
        first = data[regs[0]]
        label = TASKS[task]["name"]
        maps[label] = {name(r): d["latents"].float() for r, d in data.items()}
        colors[label] = first["color"]
        background = TASKS[task]["make"](1, "cpu").render(torch.full((1, 2), -1.0))[0]
        references[label] = (background, first["points"])
        notes[label] = {name(r): f"ρ {cells[task, r, seed]['distance_rho']:.2f}" for r in regs}
        best[label] = name(max(regs, key=lambda r: cells[task, r, seed]["distance_rho"]))
    if maps:
        plots.latent_maps(maps, colors, references=references, notes=notes, highlight=best).savefig(
            out / "latent_maps.png", dpi=150, bbox_inches="tight"
        )

    for task in summary:
        curves = {name(r): cells[task, r, seed]["losses"]["pred"] for r in regs if (task, r, seed) in cells}
        fig = plots.curves(curves, smooth=5, ylabel=f"{TASKS[task]['name']}: prediction loss", xlabel="step / 10")
        fig.savefig(out / f"training_{task}.png", dpi=150, bbox_inches="tight")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument("--out", type=Path, default=ROOT, help="where to write; this folder by default")
    args = parser.parse_args()
    cells = load(args.runs)
    print(f"{len(cells)} cells")
    if not cells:
        raise SystemExit(f"no runs in {args.runs}: run `python run.py grid` first; nothing was changed")
    shutil.rmtree(args.out / "cells", ignore_errors=True)
    for (task, reg, seed), m in cells.items():
        path = args.out / "cells" / task / reg / f"seed{seed}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(m))
    summary = summarize(cells)
    (args.out / "results.json").write_text(json.dumps(summary, indent=1))
    (args.out / "tables.md").write_text(tables(summary))
    figures(summary, cells, args.runs, args.out / "figures")
    print((args.out / "tables.md").read_text())


if __name__ == "__main__":
    main()
