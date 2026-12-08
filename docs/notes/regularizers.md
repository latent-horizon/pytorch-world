---
sidebar: false
aside: false
prev: false
next: false
---

<div class="tw-post">

<span class="tw-post__meta">December 2026 · <a href="https://github.com/latent-horizon/pytorch-world/tree/main/experiments/regularizers">code and data</a></span>

# Which anti-collapse regularizer lets a JEPA plan through walls?

A JEPA world model trained end to end, with no EMA target and no stop-gradient, relies on one term to keep its latent from collapsing. We swapped that term, and nothing else, across four choices: [SIGReg](https://arxiv.org/abs/2511.08544), [VICReg](https://arxiv.org/abs/2105.04906), [SVReg and Slow SVReg](https://arxiv.org/abs/2611.35007). We then planned with CEM on D4RL's U-maze and Medium maze and on PLDM's Two-Rooms.

## Only Slow SVReg reaches the far goals

Hard goals sit at least 5 cells away in the U-maze, 7 in Medium, and in the other room in Two-Rooms, so the planner has to go around walls. Slow SVReg reaches 42%, 51% and 50% of them. In the mazes, every other regularizer does no better than random actions.

<RegSuccess level="hard" />

On easy goals, 1–2 cells away or in the same room, most regularizers do well, but VICReg in both mazes and SVReg on Medium fall below random actions.

<RegSuccess level="easy" />

## Geometry predicts planning, content does not

All four latents can encode the point's position: SIGReg's linear probe reaches R² ≥ 0.99. What separates them is whether **distance in the latent follows the path through the maze**. Slow SVReg's ρ is 0.83–0.84 in the mazes. SIGReg's is about 0.3, so its planner heads straight into walls.

<RegGeometry measure="distance_rho" />

The position probe shows that content is not the issue: SIGReg reads out position as well as Slow SVReg on every task (R² ≥ 0.99), yet plans far worse.

<RegGeometry measure="position_r2" />

The effective dimension shows the failures: VICReg collapses to 1–3 dimensions in both mazes at this weight, and one SVReg seed on Medium falls to 1.1.

<RegGeometry measure="eff_dim" />

## What the latents look like

<RegLatentMaps task="umaze" :caption="false" />

<RegLatentMaps task="medium" :caption="false" />

<RegLatentMaps task="two_rooms" />

Slow SVReg lays the Medium maze out along its corridors: brush a corner of the maze and its states light up at one end of the map. In SIGReg, the same states run through the middle of the map, on top of states from the other end of the maze. VICReg breaks the maze into a few clusters. In Two-Rooms, Slow SVReg splits the rooms into two sheets that meet at the door.

## Training

A low prediction loss is not a good sign on its own. On Medium, VICReg's prediction loss falls to zero because its latent has collapsed, so the next latent is trivial to predict. SVReg's loss on Medium drops early and then climbs back, in the run whose map tangles (ρ 0.12). Slow SVReg starts near zero because its gated predictor begins close to copying the current latent.

<RegTraining task="umaze" :caption="false" />

<RegTraining task="medium" :caption="false" />

<RegTraining task="two_rooms" />

## Summary

- Slow SVReg is the only regularizer that plans to far goals in the mazes, and the best on Two-Rooms.
- Planning success follows the latent's geometry (does distance follow the maze?), not its content (can position be read out?).
- One weight and one learning rate per method for all tasks; the paper tunes both per task, and VICReg would likely do better with a larger covariance weight.
- Results vary between seeds in some cells; the models are small (4-layer ViT, 64×64 pixels, 5 epochs, about 10 GPU-minutes each).

Setup, commands and raw tables: [`experiments/regularizers`](https://github.com/latent-horizon/pytorch-world/tree/main/experiments/regularizers).

</div>
