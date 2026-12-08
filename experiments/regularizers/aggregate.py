"""Collect the runs of ``run.py`` into tables and figures.

    python aggregate.py [--runs runs] [--out .]

Writes, next to this file unless ``--out`` says otherwise:
    results.csv                         one row per (task, method): pooled success with 95% Wilson intervals, and
                                        the mean and standard deviation of the geometry over seeds
    seeds.csv                           one row per (task, method, seed)
    figures/success.png                 planning success on easy and hard goals, every task
    figures/distance_fidelity.png       distance fidelity (Spearman ρ of latent cost against path length)
    figures/latent_maps.png             the two leading principal components of each latent, first seed
    figures/latent_maps.json            the same maps as data, for the interactive figure of the note
    figures/maze_<task>.png             each task's empty scene, the background of the maps
    figures/training_<task>.png         prediction loss during training, first seed
    figures/training.json               the same losses as data, for the interactive figure of the note
    figures/goals_<task>.png            the first easy and hard start and goal frames of each task, side by side
    figures/goals.json                  how far each of those goals is, for the note
"""

import argparse
import csv
import json
import statistics
from pathlib import Path

import matplotlib
import matplotlib.pyplot
import torch

matplotlib.use("Agg")

from run import BASELINE, LEVELS, REGULARIZERS, SCALE, SEEDS, TASKS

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


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def result_rows(summary):
    rows = []
    for task, regs in summary.items():
        for reg, row in regs.items():
            out = {"task": task, "method": reg, "seeds": row["seeds"]}
            for level in LEVELS:
                rate = row[f"success_{level}"]
                out[f"success_{level}"] = round(rate["value"], 4)
                out[f"success_{level}_low"] = round(rate["low"], 4)
                out[f"success_{level}_high"] = round(rate["high"], 4)
                out[f"episodes_{level}"] = rate["n"]
            for key in GEOMETRY:
                out[f"{key}_mean"] = round(row[key]["mean"], 4) if key in row else ""
                out[f"{key}_std"] = round(row[key]["std"], 4) if key in row else ""
            out["train_minutes"] = round(row["train_minutes"], 2) if "train_minutes" in row else ""
            rows.append(out)
    return rows


def seed_rows(cells):
    tasks, methods = list(TASKS), [*REGULARIZERS, BASELINE]
    rows = []
    for (task, reg, seed), m in sorted(
        cells.items(), key=lambda c: (tasks.index(c[0][0]), methods.index(c[0][1]), c[0][2])
    ):
        out = {"task": task, "method": reg, "seed": seed}
        for level in LEVELS:
            out[f"success_{level}"] = round(sum(m["success"][level]) / len(m["success"][level]), 4)
        for key in [*GEOMETRY, "train_minutes"]:
            out[key] = round(m[key], 4) if key in m else ""
        rows.append(out)
    return rows


def principal_components(z):
    z = z - z.mean(0)
    pcs = z @ torch.linalg.svd(z, full_matrices=False).Vh[:2].T
    return pcs / pcs.abs().max()


def rounded(x, digits=3):
    return (
        [[round(v, digits) for v in row] for row in x.tolist()]
        if x.dim() == 2
        else [round(v, digits) for v in x.tolist()]
    )


def latent_map_data(task, data, cells, seed):
    first = next(iter(data.values()))
    return {
        "name": TASKS[task].name,
        "points": rounded(first["points"]),
        "distance": rounded(first["color"] / first["color"].max()),
        "maps": {
            r: {
                "pcs": rounded(principal_components(d["latents"].float())),
                "rho": round(cells[task, r, seed]["distance_rho"], 3),
                "eff_dim": round(plots.participation_ratio(d["latents"].float() - d["latents"].float().mean(0)), 2),
            }
            for r, d in data.items()
        },
    }


def separation(spec, env, start, goal):
    if hasattr(spec, "graph"):
        index = spec.graph.states.index(tuple(int(v) for v in start[:6]))
        moves = int(spec.graph.to_goal[index])
        return f"{moves} move{'s' * (moves != 1)}"
    if hasattr(env, "cells"):
        cells = round(float(env.cells(start[None], goal[None])[0]))
        return f"{cells} cell{'s' * (cells != 1)}"
    return "same room" if env.room(start) == env.room(goal) else "other room"


def goal_examples(out):
    """The first easy and hard episode of each task as the planner sees them: start and goal frames, and how far."""
    examples = {}
    for task, spec in TASKS.items():
        if task.endswith("first_person"):
            continue
        env, frames, examples[task] = spec.make(SCALE["tasks"], "cpu"), [], {}
        for level in LEVELS:
            start, goal = spec.goals(env, level, SCALE["tasks"], torch.Generator().manual_seed(1))
            frames += [env.render(start[:1]), env.render(goal[:1])]
            examples[task][level] = separation(spec, env, start[0], goal[0])
        strip = torch.cat([f[0].float() / (255 if f.dtype == torch.uint8 else 1) for f in frames], -1).clamp(0, 1)
        matplotlib.pyplot.imsave(out / f"goals_{task}.png", strip.permute(1, 2, 0).numpy())
    (out / "goals.json").write_text(json.dumps(examples))


def figures(summary, cells, runs, out):
    out.mkdir(exist_ok=True)
    regs = [r for r in REGULARIZERS if any(r in summary[t] for t in summary)]
    rates = {}
    for task, rows in summary.items():
        for level in LEVELS:
            rates[f"{TASKS[task].name}, {level}"] = {
                name(r): metrics.Rate(**rows[r][f"success_{level}"]) for r in [*regs, BASELINE] if r in rows
            }
    plots.bars(rates, xlabel="success rate", baseline="random actions").savefig(
        out / "success.png", dpi=150, bbox_inches="tight"
    )
    fidelity = {
        TASKS[task].name: {name(r): rows[r]["distance_rho"]["mean"] for r in regs if r in rows}
        for task, rows in summary.items()
    }
    plots.bars(fidelity, xlabel="distance fidelity (Spearman ρ)").savefig(
        out / "distance_fidelity.png", dpi=150, bbox_inches="tight"
    )

    seed = SEEDS[0]
    maps, colors, references, notes, best, interactive = {}, {}, {}, {}, {}, {}
    for task in summary:
        saved = {r: runs / task / r / f"seed{seed}" / "latents.pt" for r in regs}
        if not all(p.exists() for p in saved.values()):
            continue
        data = {r: torch.load(p) for r, p in saved.items()}
        first = data[regs[0]]
        label = TASKS[task].name
        maps[label] = {name(r): d["latents"].float() for r, d in data.items()}
        colors[label] = first["color"]
        background = TASKS[task].background()
        references[label] = (background, first["points"])
        image = (background.float() / (255 if background.dtype == torch.uint8 else 1)).clamp(0, 1)
        matplotlib.pyplot.imsave(out / f"maze_{task}.png", image.permute(1, 2, 0).numpy())
        interactive[task] = latent_map_data(task, data, cells, seed)
        notes[label] = {name(r): f"ρ {cells[task, r, seed]['distance_rho']:.2f}" for r in regs}
        best[label] = name(max(regs, key=lambda r: cells[task, r, seed]["distance_rho"]))
    if maps:
        plots.latent_maps(maps, colors, references=references, notes=notes, highlight=best).savefig(
            out / "latent_maps.png", dpi=150, bbox_inches="tight"
        )
        (out / "latent_maps.json").write_text(json.dumps(interactive, separators=(",", ":")))

    training = {}
    for task in summary:
        curves = {name(r): cells[task, r, seed]["losses"]["pred"] for r in regs if (task, r, seed) in cells}
        fig = plots.curves(curves, smooth=5, ylabel=f"{TASKS[task].name}: prediction loss", xlabel="step / 10")
        fig.savefig(out / f"training_{task}.png", dpi=150, bbox_inches="tight")
        training[task] = {
            r: {k: [float(f"{v:.4g}") for v in values] for k, values in cells[task, r, seed]["losses"].items()}
            for r in regs
            if (task, r, seed) in cells
        }
    (out / "training.json").write_text(json.dumps(training, separators=(",", ":")))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument("--out", type=Path, default=ROOT, help="where to write; this folder by default")
    args = parser.parse_args()
    cells = load(args.runs)
    print(f"{len(cells)} cells")
    if not cells:
        raise SystemExit(f"no runs in {args.runs}: run `python run.py grid` first; nothing was changed")
    summary = summarize(cells)
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "results.csv", result_rows(summary))
    write_csv(args.out / "seeds.csv", seed_rows(cells))
    figures(summary, cells, args.runs, args.out / "figures")
    goal_examples(args.out / "figures")
    print((args.out / "results.csv").read_text())


if __name__ == "__main__":
    main()
