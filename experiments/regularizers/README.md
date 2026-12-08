# Anti-collapse regularizers

SIGReg, VICReg, SVReg and Slow SVReg on one end-to-end JEPA world model ([`RegJEPA`](../../torch_world/models/jepa/_svreg.py)), planned with CEM on the U-maze, the Medium maze, Two-Rooms and the five [planning puzzles](../../docs/environments/index.md#planning-puzzles) (maze, key-door, Sokoban, ice, checkpoints), each puzzle in its top and first-person view. Only the regularizer changes. Results and discussion: [note](https://latent-horizon.github.io/pytorch-world/notes/regularizers).

![Planning success](figures/success.png)

## Setup

| | |
|---|---|
| model | 4-layer ViT (patch 8) → 128-d latent; 4-layer causal predictor, adaLN-zero on actions, 3-frame context; no EMA, no stop-gradient |
| loss | $\lVert \hat z_{t+1} - z_{t+1} \rVert^2 + \lambda \mathcal{R}(z)$ |
| SIGReg | Epps–Pulley on 1024 projections, per frame, after a BatchNorm projector; λ = 0.05 |
| VICReg | variance hinge + 0.04 × covariance; λ = 10 |
| SVReg | $\mathbb{E}_u \max(0, 1 - \operatorname{std}(z \cdot u))^2$ over 1024 directions; λ = 10 |
| Slow SVReg | SVReg + slowness on 1/8 of channels (β = 1/λ) + gated residual predictor (gate 0.1) |
| data | 1024 episodes × 65 steps of 64×64 frames, sticky random actions (p = 0.8); puzzles start each episode from a random valid state of the hard map |
| training | 5 epochs, 4-frame windows, batch 128, AdamW 5e-4, wd 1e-3, clip 1; 3 seeds |
| planning | CEM, horizon 8, 128 samples, 16 elites, 5 iterations, replan every step from the last 3 frames and the 2 actions between them; a goal counts in any heading (cost to the nearest of its 4 views); 60 steps (100 on Medium); puzzles 40 steps easy, 240 hard |
| goals | 32 easy (1–2 cells, same room, 2–6 moves from solving a puzzle) and 32 hard (≥ 5 cells U-maze, ≥ 7 Medium, other room, the puzzle's own start) per task |
| distance ρ | Spearman between the planning cost (from 3 frames of context) and the shortest path, 2000 held-out states against random goals; for puzzles the exact number of moves, through doors, pushes and slides |
| position R² | ridge probe from the model's prediction of a step, given the 3 before it, to the agent's position; held-out episodes |
| eff. dim | participation ratio of the latent covariance eigenvalues |

## Reproduce

```bash
cd experiments/regularizers
python run.py grid --workers 4                              # all 169 cells, resumes
python run.py cell --task medium --reg slow_svreg --seed 0  # one cell
python aggregate.py                                         # tables and figures
```

`python run.py grid --smoke` then `python aggregate.py --runs runs/smoke --out /tmp/smoke` checks the pipeline on a tiny run. To add a regularizer, add it to `REGULARIZERS` in `run.py` and rerun the grid; see [Bring your own regularizer](../../docs/guides/custom-regularizer.md).

| path | holds |
|---|---|
| `run.py` | one cell: train, probe, plan |
| `puzzles.py` | the puzzles as tasks: exact state graph, data, distances, goals |
| `aggregate.py` | `runs/` → tables and figures |
| `results.csv` | per task and method: pooled success with 95% Wilson intervals, geometry mean and std over seeds |
| `seeds.csv` | per task, method and seed |
| `figures/` | success, distance fidelity, latent maps, training curves |
| `runs/` | models, training logs, metrics and latents (not committed); a cell with a model and no `metrics.json` is only evaluated again |
