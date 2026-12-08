---
sidebar: false
aside: false
prev: false
next: false
---

<div class="tw-post">

<span class="tw-post__meta">December 2026 · <a href="https://github.com/latent-horizon/pytorch-world/tree/main/experiments/regularizers">code and data</a></span>

# Which anti-collapse regularizer lets a JEPA plan through walls?

A JEPA world model trained end to end, with no EMA target and no stop-gradient, relies on one term to keep its latent from collapsing. We swapped that term, and nothing else, across four choices: [SIGReg](https://arxiv.org/abs/2511.08544), [VICReg](https://arxiv.org/abs/2105.04906), [SVReg and Slow SVReg](https://arxiv.org/abs/2611.35007). We then planned with CEM on 13 tasks: D4RL's U-maze and Medium maze, PLDM's Two-Rooms, and our five [planning puzzles](../environments/index.md#planning-puzzles) (maze, key-door, Sokoban, ice, checkpoints), each seen from above and in first person.

## Planning success

Hard goals make the planner go around walls: at least 5 cells away in the U-maze, 7 in Medium, the other room in Two-Rooms. In the puzzles the hard goal is the whole puzzle, from its own start: 10 moves on ice, 32 in Sokoban, 82 to 110 in the others. Easy goals sit 1–2 cells away, in the same room, or 2–6 moves from solving the puzzle.

<RegGoals />

The planner starts from the last three frames and the two actions between them, the context the models were trained with, and a puzzle goal counts in any heading: the cost is to the nearest of the goal's four views. A single first-person frame does not tell where the agent is: in the maze, 73% of the views are pixel-identical to a view from another cell. Planning from one frame toward one goal view, SIGReg reached 16% of the easy first-person maze goals; with context and any heading, 69%.

<RegMatrix measure="success_hard" />

In the point mazes, Slow SVReg reaches 41%, 46% and 55% of the hard goals; no other regularizer reaches 8% in the mazes. No regularizer solves a single puzzle from its start, in either view; random actions solve ice 9% of the time.

<RegMatrix measure="success_easy" />

Easy goals separate the methods in the puzzles, and SIGReg wins in both views. From above it reaches 100% in the maze, 74% in key-door, 51% on ice and 92% in checkpoints, against 47%, 31%, 9% and 19% for random actions. In first person it reaches 69%, 40%, 27% and 86%. Sokoban defeats every method in both views. Slow SVReg stays at or below random on every top-view puzzle.

## What predicts planning

In the point mazes, planning follows the latent's geometry: whether the planning cost follows the path through the maze (Spearman 0.66 between ρ and hard-goal success over the 12 point-maze cells). Slow SVReg's ρ is 0.81–0.82 in the mazes, SIGReg's 0.19–0.27.

<RegScatter measure="distance_rho" level="hard" />

The puzzles break that rule, and position does not replace it. Over the 40 puzzle cells, the rank correlation with easy-goal success is 0.10 for distance ρ and 0.08 for position R². Slow SVReg's ρ is 0.73 in checkpoints from above, yet it reaches 17% of the easy goals; SIGReg's first-person maze probe reads no position at all (R² −0.07), yet it reaches 69%. The effective dimension tracks puzzle success best (0.44): SIGReg keeps 10–25 dimensions on every puzzle.

<RegScatter measure="position_r2" level="easy" />

<RegMatrix measure="distance_rho" />

<RegMatrix measure="position_r2" />

The effective dimension shows the collapses: VICReg falls to 1–2 dimensions on every puzzle and in both mazes at this weight, and SVReg to 1.7–2.3 in the top-view maze, key-door and checkpoints.

<RegMatrix measure="eff_dim" />

## What the latents look like

Brush a region of the scene to light up its states in each latent map.

### Point mazes

<RegLatentMaps task="umaze" :caption="false" />

<RegLatentMaps task="medium" :caption="false" />

<RegLatentMaps task="two_rooms" :caption="false" />

Slow SVReg lays the Medium maze out along its corridors: brush a corner of the maze and its states light up at one end of the map. In SIGReg, the same states run through the middle of the map, on top of states from the other end of the maze. VICReg breaks the maze into a few clusters. In Two-Rooms, Slow SVReg splits the rooms into two sheets that meet at the door.

### Puzzles, top view

<RegLatentMaps task="maze_top" :caption="false" />

<RegLatentMaps task="key_door_top" :caption="false" />

<RegLatentMaps task="sokoban_top" :caption="false" />

<RegLatentMaps task="ice_top" :caption="false" />

<RegLatentMaps task="checkpoints_top" :caption="false" />

### Puzzles, first-person view

<RegLatentMaps task="maze_first_person" :caption="false" />

<RegLatentMaps task="key_door_first_person" :caption="false" />

<RegLatentMaps task="sokoban_first_person" :caption="false" />

<RegLatentMaps task="ice_first_person" :caption="false" />

<RegLatentMaps task="checkpoints_first_person" />

## Training

A low prediction loss is not a good sign on its own. On Medium, VICReg's prediction loss falls to zero because its latent has collapsed, so the next latent is trivial to predict. SVReg's loss on Medium drops early and then climbs back, in the run whose map tangles (ρ 0.12). Slow SVReg starts near zero because its gated predictor begins close to copying the current latent.

<RegTrainingGrid group="point" :caption="false" />

<RegTrainingGrid group="top" :caption="false" />

<RegTrainingGrid group="first_person" />

## Summary

- In the point mazes, Slow SVReg is the only regularizer that plans to far goals, and planning follows the latent's geometry.
- No regularizer solves a puzzle from its start; CEM with horizon 8 does not plan 10–110 discrete moves ahead here.
- On easy puzzle goals SIGReg wins in both views; neither distance fidelity nor a position probe predicts which method plans in the puzzles.
- First person needs context: one frame is ambiguous, and planning from three frames toward a goal in any heading lifts SIGReg above random actions on four of the five first-person puzzles, up from one with a single frame.
- One weight and one learning rate per method for all tasks; the paper tunes both per task, and VICReg would likely do better with a larger covariance weight. The models are small (4-layer ViT, 64×64 pixels, 5 epochs, 10–13 GPU-minutes of training each).

Setup, commands and raw tables: [`experiments/regularizers`](https://github.com/latent-horizon/pytorch-world/tree/main/experiments/regularizers).

</div>
