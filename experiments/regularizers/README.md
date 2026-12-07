# Anti-collapse regularizers

SIGReg, VICReg, SVReg and Slow SVReg on one end-to-end JEPA world model ([`RegJEPA`](../../torch_world/models/jepa/_svreg.py)), planned with CEM on the U-maze, the Medium maze and Two-Rooms. Only the regularizer changes.

## Results

![Planning success](figures/success.png)

| hard-goal success | SIGReg | VICReg | SVReg | Slow SVReg | random |
|---|---|---|---|---|---|
| U-maze | 0% | 0% | 2% | **42%** | 0% |
| Medium | 0% | 0% | 1% | **51%** | 0% |
| Two-Rooms | 23% | 32% | 36% | **50%** | 0% |

| distance fidelity ρ | SIGReg | VICReg | SVReg | Slow SVReg |
|---|---|---|---|---|
| U-maze | 0.35 ± 0.02 | 0.39 ± 0.17 | 0.76 ± 0.03 | **0.83 ± 0.10** |
| Medium | 0.34 ± 0.02 | 0.16 ± 0.11 | 0.46 ± 0.38 | **0.84 ± 0.05** |
| Two-Rooms | 0.29 ± 0.02 | 0.54 ± 0.22 | 0.61 ± 0.02 | **0.69 ± 0.04** |

Success pools 3 seeds × 32 goals; ρ is mean ± std over seeds. Easy goals, position R² and effective dimension: [`tables.md`](tables.md).

- **Slow SVReg is the only one that reaches hard maze goals** (42%, 51%), with 93–99% on easy goals.
- **Geometry predicts planning, content does not.** SIGReg decodes position perfectly (R² ≥ 0.99) but its latent distances ignore walls (ρ ≈ 0.3) and it fails every hard maze goal.
- **SVReg without slowness is unstable.** It keeps the U-maze map (ρ 0.76) but on Medium one seed collapses (effective dimension 1.1).
- **VICReg collapses at λ = 10** in both mazes (effective dimension 1–3); it was not tuned.

![Latent maps](figures/latent_maps.png)

First two principal components of each latent (first seed) for 1500 free states, colored by shortest-path distance from the top-left corner.

## Setup

| | |
|---|---|
| model | 4-layer ViT (patch 8) → 128-d latent; 4-layer causal predictor, adaLN-zero on actions, 3-frame context; no EMA, no stop-gradient |
| loss | $\lVert \hat z_{t+1} - z_{t+1} \rVert^2 + \lambda \mathcal{R}(z)$ |
| SIGReg | Epps–Pulley on 1024 projections, per frame, after a BatchNorm projector; λ = 0.05 |
| VICReg | variance hinge + 0.04 × covariance; λ = 10 |
| SVReg | $\mathbb{E}_u \max(0, 1 - \operatorname{std}(z \cdot u))^2$ over 1024 directions; λ = 10 |
| Slow SVReg | SVReg + slowness on 1/8 of channels (β = 1/λ) + gated residual predictor (gate 0.1) |
| data | 1024 episodes × 65 steps of 64×64 frames, sticky random actions (p = 0.8) |
| training | 5 epochs, 4-frame windows, batch 128, AdamW 5e-4, wd 1e-3, clip 1; 3 seeds |
| planning | CEM, horizon 8, 128 samples, 16 elites, 5 iterations, replan every step; 60 steps (100 on Medium) |
| goals | easy: 1–2 cells (same room); hard: ≥ 5 cells U-maze, ≥ 7 Medium (other room) |
| ρ | Spearman between latent cost and shortest path, 2000 state pairs |

## Caveats

- One λ and learning rate per method for all tasks; the paper tunes both per task.
- Seed variance is large for some cells, and GPU runs are not bit-for-bit reproducible.
- Random actions run once (32 episodes).

## Reproduce

```bash
cd experiments/regularizers
python run.py grid --workers 4                              # all 39 cells, resumes
python run.py cell --task medium --reg slow_svreg --seed 0  # one cell
python aggregate.py                                         # cells/, results.json, tables.md, figures/
```

`python run.py grid --smoke` then `python aggregate.py --runs runs/smoke --out /tmp/smoke` checks the pipeline on a tiny run. To add a regularizer, add it to `REGULARIZERS` in `run.py` and rerun the grid; see [Bring your own regularizer](../../docs/guides/custom-regularizer.md).

| path | holds |
|---|---|
| `run.py` | one cell: train, probe, plan |
| `aggregate.py` | `runs/` → `cells/`, `results.json`, `tables.md`, `figures/` |
| `cells/<task>/<reg>/seed<k>.json` | per-cell metrics, including success per episode |
| `runs/` | models, latents and logs (not committed) |
