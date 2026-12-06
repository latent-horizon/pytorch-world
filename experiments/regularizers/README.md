# Anti-collapse regularizers for JEPA world models

A comparison of four anti-collapse regularizers for an end-to-end JEPA world model (SIGReg, VICReg, SVReg and Slow SVReg) on three goal-reaching tasks: D4RL's U-maze and Medium maze, and PLDM's Two-Rooms. Everything except the regularizer is held fixed: data, encoder, predictor, training budget and planner.

## Results

**Slow SVReg is the only regularizer that reaches hard goals in the mazes**, and its latent distances follow the shortest path through the maze far better than the others'.

![Planning success](figures/success.png)

| hard goals | SIGReg | VICReg | SVReg | **Slow SVReg** | random actions |
|---|---|---|---|---|---|
| U-maze | 0% | 0% | 2% | **42%** | 0% |
| Medium | 0% | 0% | 1% | **51%** | 0% |
| Two-Rooms | 23% | 32% | 36% | **50%** | 0% |

| distance fidelity ρ | SIGReg | VICReg | SVReg | **Slow SVReg** |
|---|---|---|---|---|
| U-maze | 0.35 ± 0.02 | 0.39 ± 0.17 | 0.76 ± 0.03 | **0.83 ± 0.10** |
| Medium | 0.34 ± 0.02 | 0.16 ± 0.11 | 0.46 ± 0.38 | **0.84 ± 0.05** |
| Two-Rooms | 0.29 ± 0.02 | 0.54 ± 0.22 | 0.61 ± 0.02 | **0.69 ± 0.04** |

Hard-goal success pools three training seeds (96 episodes); ρ is mean ± standard deviation over the seeds. Full tables below.

### Findings

1. **Slow SVReg plans through walls.** On hard goals it succeeds on 42% (U-maze), 51% (Medium) and 50% (Two-Rooms) of episodes; every other regularizer reaches 0–2% in the mazes, no better than random actions, and 23–36% in Two-Rooms. On easy goals it reaches 99%, 99% and 93%. It is also the most consistent across seeds on Medium (hard 59%, 38%, 56%), but not on the U-maze, where one seed solves every hard goal and the other two solve 9% and 16%.
2. **Geometry, not content, predicts planning.** SIGReg reads the position almost perfectly (R² ≥ 0.99) and keeps the richest latent (effective dimension 22–27), yet its latent distances barely follow the walls (ρ 0.29–0.35) and it fails every hard maze goal. Slow SVReg's latents read the position just as well and add a distance that follows the maze (ρ 0.83–0.84 in the mazes).
3. **Plain SVReg keeps the U-maze map but is unstable on Medium.** In the U-maze its geometry is close to Slow SVReg's (ρ 0.76, 93% on easy goals) but it rarely reaches hard goals (2%). On Medium its seeds diverge: one keeps a good map (ρ 0.87), one collapses to an effective dimension of 1.1, and easy success averages 32%, below random actions (69%). The slowness term and the gated residual are what make the map reliable.
4. **VICReg collapses at this weight.** In both mazes its latent falls to an effective dimension of 1–3 and plans worse than random actions on easy goals (24% and 15% against 41% and 69%). Its covariance term (coefficient 0.04 at λ = 10) is too weak to keep the coordinates apart here; this is a statement about this untuned setting, not about a tuned VICReg.

### Latent maps

![Latent maps](figures/latent_maps.png)

The two leading principal components of each model's latent for 1500 free states (first seed), colored by the shortest-path distance from the top-left corner; the first column draws the same states in the maze, and the frame marks the highest ρ of each row. Slow SVReg lays the Medium maze out along its corridors (ρ 0.88) and splits Two-Rooms into two sheets ordered along the path through the door. SVReg unrolls the U-maze into one band (ρ 0.79, the row's best for this seed) but tangles Medium (ρ 0.12). SIGReg folds states at opposite ends of each maze onto each other at the center of its latent. VICReg collapses to a few points in the mazes and to a one-dimensional curve in Two-Rooms.

![Distance fidelity](figures/distance_fidelity.png)

### All results

#### U-maze

| | SIGReg | VICReg | SVReg | Slow SVReg | random actions |
|---|---|---|---|---|---|
| success, easy | 71% | 24% | 93% | 99% | 41% |
| success, hard | 0% | 0% | 2% | 42% | 0% |
| distance ρ | 0.35 ± 0.02 | 0.39 ± 0.17 | 0.76 ± 0.03 | 0.83 ± 0.10 | |
| position R² | 1.00 ± 0.00 | 0.40 ± 0.21 | 1.00 ± 0.00 | 1.00 ± 0.00 | |
| eff. dim | 21.72 ± 0.78 | 1.20 ± 0.34 | 8.70 ± 0.64 | 8.00 ± 0.64 | |

#### Medium

| | SIGReg | VICReg | SVReg | Slow SVReg | random actions |
|---|---|---|---|---|---|
| success, easy | 88% | 15% | 32% | 99% | 69% |
| success, hard | 0% | 0% | 1% | 51% | 0% |
| distance ρ | 0.34 ± 0.02 | 0.16 ± 0.11 | 0.46 ± 0.38 | 0.84 ± 0.05 | |
| position R² | 0.99 ± 0.00 | 0.52 ± 0.45 | 0.63 ± 0.33 | 0.99 ± 0.00 | |
| eff. dim | 27.18 ± 0.36 | 1.94 ± 1.13 | 4.75 ± 3.22 | 7.52 ± 0.18 | |

#### Two-Rooms

| | SIGReg | VICReg | SVReg | Slow SVReg | random actions |
|---|---|---|---|---|---|
| success, easy | 72% | 56% | 95% | 93% | 59% |
| success, hard | 23% | 32% | 36% | 50% | 0% |
| distance ρ | 0.29 ± 0.02 | 0.54 ± 0.22 | 0.61 ± 0.02 | 0.69 ± 0.04 | |
| position R² | 1.00 ± 0.00 | 0.65 ± 0.51 | 1.00 ± 0.00 | 1.00 ± 0.00 | |
| eff. dim | 21.89 ± 0.60 | 3.09 ± 2.18 | 9.66 ± 0.59 | 11.13 ± 0.80 | |

Training curves: [U-maze](figures/training_umaze.png), [Medium](figures/training_medium.png), [Two-Rooms](figures/training_two_rooms.png). Per-cell metrics, including success per episode: [`cells/`](cells/).

### Caveats

- One weight and learning rate per method for all three tasks; the paper tunes both per method and task. VICReg in particular would likely do better with a larger covariance weight.
- Three training seeds, and seed-to-seed variation is large for some cells (Slow SVReg on the U-maze, SVReg and VICReg on Medium). GPU training is not bit-for-bit reproducible; two earlier executions of the same protocol gave Slow SVReg 55% / 60% / 54% and 66% / 38% / 42% on the hard goals, with the same ranking.
- Random actions run once (32 episodes), so their rate is noisy (easy goals: 41–69% across tasks).
- Small models trained briefly: a 4-layer ViT at 64×64 pixels, 5 epochs, about 2.5 GPU-minutes per model (10.6 minutes each with four sharing one GB10).

## Method

### The model

[`RegJEPA`](../../torch_world/models/jepa/_svreg.py) encodes each 64×64 frame to one 128-dimensional latent with a 4-layer ViT (patch 8). A 4-layer causal transformer, conditioned on actions through adaLN-zero, predicts the next latent from the last three. There is no EMA target and no stop-gradient, so the regularizer alone keeps the latent from collapsing:

$$
\mathcal{L} = \lVert \hat z_{t+1} - z_{t+1} \rVert^2 + \lambda\, \mathcal{R}(z) \;(+\, \beta\, \mathcal{R}_{\mathrm{slow}})
$$

### The regularizers

| | penalty $\mathcal{R}(z)$ | applied to | weight |
|---|---|---|---|
| **SIGReg** ([LeJEPA](https://arxiv.org/abs/2511.08544)) | Epps–Pulley distance of 1024 random 1D projections from a standard normal | each frame's batch, after a BatchNorm MLP projector (LeWM's SIGReg-BN) | λ = 0.05 (LeWM) |
| **VICReg** ([Bardes et al.](https://arxiv.org/abs/2105.04906)) | hinge on each coordinate's standard deviation, plus 0.04 × the mean squared off-diagonal covariance | all frames of the batch | λ = 10 |
| **SVReg** ([Ren et al.](https://arxiv.org/abs/2611.35007)) | $\mathbb{E}_u \max(0,\,1 - \operatorname{std}(z\cdot u))^2$ over 1024 random unit directions $u$ | all frames of the batch | λ = 10 |
| **Slow SVReg** ([Ren et al.](https://arxiv.org/abs/2611.35007)) | SVReg, plus $\mathcal{R}_{\mathrm{slow}} = \mathbb{E}_t\lVert b_{t+1}-b_t\rVert^2 / (2\operatorname{tr}\operatorname{Var} b)$ on the last eighth of the channels $b$, and a gated residual predictor $\hat z_{t+1} = z_t + c \odot f(z_{\le t}, a_t)$ with $c$ initialized at 0.1 | all frames of the batch | λ = 10, β = 1/λ |

λ = 10 is the paper's selected weight for the Medium maze. Unlike the paper, there is no per-task tuning of the weight or the learning rate: one setting per method for all three tasks.

### Tasks and data

A point mass seen from above, rendered at 64×64 pixels and moved by velocity actions in $[-1, 1]^2$:

- **U-maze** and **Medium**: [`PointMaze`](../../torch_world/envs/point_maze.py) with D4RL's 5×5 and 8×8 layouts. A step moves at most half a cell, and a move into a wall stops at it.
- **Two-Rooms**: [`TwoRooms`](../../torch_world/envs/two_rooms.py), the unit square split by a wall with one door.

Each task trains on 1024 random episodes of 65 steps, each action kept with probability 0.8 so episodes wander along the corridors (seed 0). Another 256 episodes of 17 steps (seed 2) are held out for the probes.

### Training

5 epochs of 4-frame windows, batch 128, AdamW at learning rate 5e-4 with weight decay 1e-3, gradient-norm clipping at 1, three training seeds per (task, regularizer). About 2.5 minutes per model on one GB10.

### Evaluation

- **Planning success.** CEM model-predictive control: 8 steps ahead, 128 samples, 16 elites, 5 iterations, cost summed over the predicted path, first action executed, replanned every step. 32 easy and 32 hard goals per task, from fixed starts (seed 1). In the mazes, easy goals lie 1–2 cells from the start along the maze and hard ones at least 5 (U-maze) or 7 cells (Medium) away; in Two-Rooms, easy goals are in the start's room and hard ones in the other room, through the door. Budget: 60 steps (100 on Medium). An episode succeeds if the point comes within half a cell (0.1 in Two-Rooms) of the goal at any step. Rates pool the three seeds (96 episodes) with 95% Wilson intervals; random actions run once (32 episodes).
- **Distance fidelity (geometry).** For 2000 random pairs of free states, the Spearman correlation between the model's planning cost (squared latent distance) and the shortest path between the two states through the maze (cells along the maze; around the wall through the door in Two-Rooms).
- **Position R² (content).** A ridge probe reads the point's position from the latent, fit on half of the held-out episodes and scored on the other half.
- **Effective dimension.** The participation ratio $(\sum\lambda)^2/\sum\lambda^2$ of the held-out latents' covariance eigenvalues.
- **Latent maps.** For 1500 free states, the two leading principal components of each latent (first seed), colored by shortest-path distance from the top-left corner.

## Reproduce

```bash
cd experiments/regularizers
python run.py grid --workers 4          # 39 cells; skips cells already done
python run.py cell --task medium --reg slow_svreg --seed 0     # one cell
python run.py grid --smoke             # a tiny run that checks the pipeline, in runs/smoke/
python aggregate.py --runs runs/smoke --out /tmp/smoke   # its tables and figures, away from the real ones
python aggregate.py                     # writes everything below
```

To add a regularizer, add an entry to `REGULARIZERS` in `run.py` (any module mapping latents `(..., N, D)` to a scalar, see [Bring your own regularizer](../../docs/guides/custom-regularizer.md)) and run the grid again: only its cells train.

## Files

| path | holds |
|---|---|
| `run.py` | the experiment: one cell = train one model, measure it, plan with it |
| `aggregate.py` | collects the runs into the files below |
| `runs/<task>/<reg>/seed<k>/` | per cell: `metrics.json`, `model.pt`, `latents.pt` (first seed), `log.txt` (not committed) |
| `cells/<task>/<reg>/seed<k>.json` | the metrics of every cell: success per episode, geometry, training losses |
| `results.json` | pooled success rates with intervals, geometry means and standard deviations |
| `tables.md` | the results tables |
| `figures/success.png` | planning success, easy and hard goals |
| `figures/distance_fidelity.png` | distance fidelity per task |
| `figures/latent_maps.png` | latent maps |
| `figures/training_<task>.png` | prediction loss during training, first seed |
