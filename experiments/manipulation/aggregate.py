"""Collect the runs of ``run.py`` into the tables of the note.

    python aggregate.py [--runs runs] [--out .]

Writes, next to this file unless ``--out`` says otherwise:
    results.csv     one row per (task, method). For the models, on held-out windows: ``skill_k``, one minus the
                    model's open-loop error ``k`` chunks ahead over the error of copying the first frame forward (above
                    0 beats copying); ``action_effect_k``, the error with another window's actions over the error with
                    the true ones, minus one (above 0: the prediction depends on the actions); ``top1_k``, the share of
                    windows whose true action sequence the model ranks first of 64 by the latent distance of its
                    rollout to the real frame ``k`` chunks ahead (chance 1/64); and ``rank_k``, its mean rank as a share
                    of 63 (chance 0.5, best 0). ``_low`` and ``_high`` bound a 95% bootstrap interval over windows.
                    For closed loops, the success rate with a 95% Wilson interval.
    figures/held_out.png
                    prediction skill and top-1 ranking 4 chunks ahead, per task and encoder, with their intervals
"""

import argparse
import csv
import json
from pathlib import Path

import torch
from run import BASELINES, CANDIDATES, ENCODERS, SEEDS, TASKS

from torch_world import metrics

ROOT = Path(__file__).parent
HORIZONS = (1, 4)
COLORS = {"pixels": "#257de0", "dinov2": "#f47230", "vjepa21": "#00b894"}
MARKERS = {"pixels": "o", "dinov2": "s", "vjepa21": "D"}
LABELS = {"pixels": "pixel patches", "dinov2": "DINOv2 ViT-S", "vjepa21": "V-JEPA 2.1 ViT-B"}
PANELS = {"skill_4": "prediction skill over copying the frame", "top1_4": "true actions ranked first of 64"}
RESAMPLES = 2000


def load(runs):
    cells, planners = {}, set()
    for path in sorted(runs.glob("*/*/seed*/metrics.json")):
        m = json.loads(path.read_text())
        planners.add(json.dumps(m.get("planner"), sort_keys=True))
        if len(planners) > 1:
            raise ValueError(f"{path} was planned with {m.get('planner')}, unlike the runs before it; rerun it")
        cells[m["task"], m["method"], m["seed"]] = m
    return cells


def bootstrap(statistic, *columns):
    """The statistic of the windows and a 95% percentile interval over ``RESAMPLES`` resamples of them."""
    generator = torch.Generator().manual_seed(0)
    n = len(columns[0])
    draws = torch.randint(n, (RESAMPLES, n), generator=generator)
    values = torch.stack([statistic(*(c[d] for c in columns)) for d in draws])
    low, high = values.quantile(torch.tensor([0.025, 0.975], dtype=values.dtype))
    return statistic(*columns).item(), low.item(), high.item()


def with_interval(row, name, value):
    row[name], row[f"{name}_low"], row[f"{name}_high"] = (round(v, 4) for v in value)


def model_columns(cell, row):
    rollout = {k: torch.tensor(v, dtype=torch.float64) for k, v in cell["rollout"].items()}
    for k in HORIZONS:
        model, shuffled, persistence = (rollout[name][:, k - 1] for name in ("model", "shuffled", "persistence"))
        with_interval(row, f"skill_{k}", bootstrap(lambda m, p: 1 - m.mean() / p.mean(), model, persistence))
        with_interval(row, f"action_effect_{k}", bootstrap(lambda m, s: s.mean() / m.mean() - 1, model, shuffled))
        ranks = torch.tensor(cell["rank"][str(k)], dtype=torch.float64)
        with_interval(row, f"top1_{k}", bootstrap(lambda r: (r == 0).double().mean(), ranks))
        with_interval(row, f"rank_{k}", bootstrap(lambda r: r.mean() / (CANDIDATES - 1), ranks))
    row["windows"] = len(rollout["model"])
    row["train_minutes"] = round(cell["train_minutes"], 1)


def result_rows(cells):
    rows = []
    for task, (suite, name) in TASKS.items():
        for method in (*ENCODERS, *BASELINES):
            for seed in SEEDS:
                cell = cells.get((task, method, seed))
                if cell is None:
                    continue
                row = {"task": task, "suite": suite, "dataset": name, "method": method, "seed": seed}
                if "rollout" in cell:
                    model_columns(cell, row)
                if "success" in cell:
                    success = torch.tensor([s for episodes in cell["success"].values() for s in episodes])
                    rate = metrics.success_rate(success)
                    row |= {"success": round(rate.value, 4), "success_low": round(rate.low, 4)}
                    row |= {"success_high": round(rate.high, 4), "episodes": rate.n}
                rows.append(row)
    return rows


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def figure(rows, path):
    import matplotlib.pyplot as plt

    tasks = list(TASKS)[::-1]
    models = {(r["task"], r["method"]): r for r in rows if "skill_4" in r}
    fig, axes = plt.subplots(1, len(PANELS), figsize=(10, 4.2), sharey=True)
    for ax, (column, title) in zip(axes, PANELS.items()):
        for offset, method in zip((0.22, 0, -0.22), ENCODERS):
            ys, xs, lows, highs = [], [], [], []
            for y, task in enumerate(tasks):
                row = models.get((task, method))
                if row:
                    ys.append(y + offset)
                    xs.append(row[column])
                    lows.append(row[column] - row[f"{column}_low"])
                    highs.append(row[f"{column}_high"] - row[column])
            ax.errorbar(
                xs, ys, xerr=[lows, highs], fmt=MARKERS[method], color=COLORS[method], markersize=6,
                elinewidth=2, capsize=0, label=LABELS[method],
            )  # fmt: skip
        reference = 0 if column == "skill_4" else 1 / CANDIDATES
        ax.axvline(reference, color="#9c9c9c", linewidth=1, zorder=0)
        ax.set_title(title, fontsize=10, loc="left")
        ax.grid(axis="x", color="#e5e5e5", linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for y in (2.5, 3.5):
            ax.axhline(y, color="#d0d0d0", linewidth=0.8, linestyle=":")
    axes[0].set_xlabel("1 − model error / error of copying the first frame (0: no better)", fontsize=8)
    axes[1].set_xlabel("share of held-out windows (chance 1/64)", fontsize=8)
    axes[1].set_xlim(0, 1)
    axes[0].set_yticks(range(len(tasks)), [f"{t} ({TASKS[t][0]})" for t in tasks])
    axes[0].legend(loc="lower left", fontsize=8, frameon=False)
    fig.tight_layout()
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=160)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument("--out", type=Path, default=ROOT)
    args = parser.parse_args()
    rows = result_rows(load(args.runs))
    write_csv(args.out / "results.csv", rows)
    figure(rows, args.out / "figures" / "held_out.png")
    print(f"{len(rows)} rows in {args.out / 'results.csv'}")


if __name__ == "__main__":
    main()
