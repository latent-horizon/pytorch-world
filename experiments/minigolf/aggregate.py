"""Collect the runs of ``run.py`` into the tables and figures of the note.

    python aggregate.py [--runs runs] [--out .]

Writes, next to this file unless ``--out`` says otherwise:
    results.csv          one row per (hole, method): trials holed with a 95% Wilson interval, mean shots of the holed
                         trials, mean closest approach, and for the models the position R² over seeds
    seeds.csv            one row per (hole, method, seed)
    tiers.csv            success rate per (tier, method) and over all holes, every trial pooled, with a 95% Wilson
                         interval
    figures/holes.png    the 13 holes at the 64-pixel resolution the models see, easiest first
"""

import argparse
import csv
import json
import statistics
from pathlib import Path

import torch
from PIL import Image
from run import HOLES, METHODS, PLANNER, SEEDS, make

from torch_world import metrics

ROOT = Path(__file__).parent


def load(runs):
    cells = {}
    for path in sorted(runs.glob("*/*/seed*/metrics.json")):
        m = json.loads(path.read_text())
        if m.get("planner") != PLANNER:
            raise ValueError(f"{path} was planned with {m.get('planner')}, not {PLANNER}; delete it and rerun")
        cells[m["hole"], m["method"], m["seed"]] = m
    return cells


def mean(values):
    return round(statistics.mean(values), 4) if values else ""


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def result_rows(cells):
    rows = []
    for hole in HOLES:
        for method in METHODS:
            seeds = [cells[hole, method, s] for s in SEEDS if (hole, method, s) in cells]
            if not seeds:
                continue
            holed = torch.tensor([x for m in seeds for x in m["holed"]], dtype=torch.float)
            rate = metrics.success_rate(holed)
            r2 = [m["position_r2"] for m in seeds if "position_r2" in m]
            rows.append(
                {
                    "hole": hole,
                    "tier": seeds[0]["tier"],
                    "method": method,
                    "seeds": len(seeds),
                    "budget": seeds[0]["budget"],
                    "holed": round(rate.value, 4),
                    "holed_low": round(rate.low, 4),
                    "holed_high": round(rate.high, 4),
                    "trials": rate.n,
                    "shots": mean([s for m in seeds for s in m["shots"] if s > 0]),
                    "closest": mean([c for m in seeds for c in m["closest"]]),
                    "position_r2_mean": mean(r2),
                    "position_r2_std": round(statistics.stdev(r2), 4) if len(r2) > 1 else "",
                    "train_minutes": mean([m["train_minutes"] for m in seeds if "train_minutes" in m]),
                }
            )
    return rows


def tier_rows(cells):
    rows = []
    for tier in ("easy", "medium", "hard", "all"):
        for method in METHODS:
            holed = [
                x
                for (hole, m, _), cell in cells.items()
                if m == method and (tier == "all" or cell["tier"] == tier)
                for x in cell["holed"]
            ]
            rate = metrics.success_rate(torch.tensor(holed, dtype=torch.float))
            rows.append(
                {
                    "tier": tier,
                    "method": method,
                    "success_rate": round(rate.value, 4),
                    "low": round(rate.low, 4),
                    "high": round(rate.high, 4),
                    "trials": rate.n,
                }
            )
    return rows


def seed_rows(cells):
    rows = []
    for (hole, method, seed), m in sorted(
        cells.items(), key=lambda c: (HOLES.index(c[0][0]), METHODS.index(c[0][1]), c[0][2])
    ):
        rows.append(
            {
                "hole": hole,
                "method": method,
                "seed": seed,
                "holed": round(sum(m["holed"]) / len(m["holed"]), 4),
                "closest": round(statistics.mean(m["closest"]), 4),
                "position_r2": round(m["position_r2"], 4) if "position_r2" in m else "",
            }
        )
    return rows


def holes_figure(path, size=64, scale=3, columns=7):
    tiles = [make(hole, 1, "cpu").reset()[0] for hole in HOLES]
    rows = -(-len(tiles) // columns)
    side = size * scale + 8
    sheet = Image.new("RGB", (columns * side, rows * side), "white")
    for i, tile in enumerate(tiles):
        image = Image.fromarray((tile.permute(1, 2, 0).clamp(0, 1) * 255).byte().numpy())
        sheet.paste(
            image.resize((size * scale, size * scale), Image.NEAREST), ((i % columns) * side, (i // columns) * side)
        )
    sheet.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument("--out", type=Path, default=ROOT)
    args = parser.parse_args()
    cells = load(args.runs)
    write_csv(args.out / "results.csv", result_rows(cells))
    write_csv(args.out / "seeds.csv", seed_rows(cells))
    write_csv(args.out / "tiers.csv", tier_rows(cells))
    (args.out / "figures").mkdir(exist_ok=True)
    holes_figure(args.out / "figures" / "holes.png")
    print(f"{len(cells)} cells")


if __name__ == "__main__":
    main()
