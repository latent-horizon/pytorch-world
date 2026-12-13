---
sidebar: false
aside: false
prev: false
next: false
---

<div class="tw-post">

<span class="tw-post__meta">December 2026 · <a href="https://github.com/latent-horizon/pytorch-world/tree/main/experiments/manipulation">code and data</a></span>

# How often a manipulation world model reaches its goal

We trained world models on robot manipulation data and measured one number per task: the success rate on the benchmark's own goals, judged by the benchmark's own success check. Across five tasks from OGBench and RoboCasa, **no planner reaches a single goal**. LeWAM's learned policy reaches 5% (1 of 20) on each OGBench cube task. We checked the evaluation end to end: scripted and recorded solutions succeed through the same code, and the robot's observations match the training data. The models learn what the actions do, but the benchmarks give the goal as an image in which the arm is back at rest, and the distance to that image is not a cost a planner can follow.

## Success rate

| method | cube-single | cube-double | scene | puzzle-3x3 | open-drawer |
|---|---|---|---|---|---|
| random actions | 0% | 0% | 0% | 0% | 0% |
| RoboJEPA, pixel patches | 0% | 0% | 0% | 0% | 0% |
| RoboJEPA, DINOv2 | 0% | 0% | 0% | 0% | 0% |
| RoboJEPA, V-JEPA 2.1 | 0% | 0% | 0% | 0% | 0% |
| DINO-WM | 0% | 0% | | | |
| DINO-WM + joints | 0% | 0% | | | |
| LeWAM | **5%** | **5%** | | | |
| *scripted solution* | *100%* | *100%* | | | |
| *recorded demonstration* | | | | | *100%* |

Each cell is the share of episodes that reach the goal: 40 per cell for random actions and RoboJEPA on OGBench, 20 for DINO-WM, LeWAM and the scripted solution, and 10 on open-drawer. With no success, the 95% Wilson interval is 0% to 9% for 40 episodes, 0% to 16% for 20 and 0% to 28% for 10; LeWAM's 5% (1 of 20) is 1% to 24%. The last two rows are not models: they run a known solution through the same evaluation, to show that the goals are reachable and the success check works. Empty cells were not run.

## What we measured

| suite | robot | tasks | training data | benchmark goals |
|---|---|---|---|---|
| [OGBench](../environments/index.md#ogbench) | UR5e | cube-single, cube-double, scene, puzzle-3x3 | 1,000 play episodes per task | the five evaluation goals, within OGBench's step limit (200 to 750) |
| [RoboCasa](../environments/index.md#robocasa) | mobile Franka | open-drawer | 92 demonstrations | ten held-out kitchens, the final frame of each demonstration as the goal, 1.5 times its length |
| [RoboDojo](../environments/index.md#robodojo) | two ARX X5 arms | stack-bowls, push-t, fold-clothes | 90 demonstrations each | none: RoboDojo scores policies only in its own Isaac Sim client |

Success is the benchmark's own check: on OGBench every object at its target (cubes within 4 cm), on RoboCasa its drawer-open test. Every model sees one camera at 64 × 64 pixels and gets the goal as an image.

**Models**, each trained for 10,000 updates of 64 windows of the training data:

- **[RoboJEPA](../models/jepa/robojepa.md)**: a transformer predictor (256-d, depth 6) over a frozen encoder, one token per chunk of five actions. Three encoders: raw 8 × 8 pixel patches, DINOv2 ViT-S/14 at 112 × 112, and V-JEPA 2.1 ViT-B/16 at 128 × 128.
- **[DINO-WM](../models/dino/dinowm.md)**: the DINO-WM predictor over the same frozen DINOv2 features.
- **DINO-WM + joints**: the same, also given the robot's 14 joint positions (arm and gripper). OGBench's goals come as images only, so on them it plans by the image.
- **[LeWAM](../models/jepa/lewam.md)**: a world-action model with its own ResNet-18 encoder and a flow-matching policy that outputs actions directly.

RoboJEPA and DINO-WM plan with CEM toward the goal image's embedding: over the next 25 steps it chooses one action per chunk of five, refines 512 samples over 20 iterations keeping 64 elites, runs ten steps, then plans again. RoboJEPA runs 8 episodes of each of OGBench's five goals; DINO-WM, DINO-WM + joints and LeWAM run 4, on the two cube tasks.

## Checking the evaluation

A 0% across the board can be a bug, so we checked every part of the pipeline the models do not control:

- **The goals are reachable.** OGBench's scripted policy, the one that collected the training data, solves all 40 cube episodes through the same environment code and success check, in a median of 46 steps on `cube-single` and 92 on `cube-double`, well inside the 200 and 500 allowed. Replaying RoboCasa's demonstrations opens all ten drawers.
- **The robot sees what it was trained on.** OGBench's visual tasks hide its target markers, so observations and goal images look like the dataset frames: the mean and spread of pixel values agree within 1%, actions span [−1, 1] in both, and the step limits are OGBench's.
- **The models work.** On held-out data they predict the effect of actions ([below](#what-the-models-learn)). As a check, not a benchmark score: toward the frame 25 steps later in a held-out episode, the protocol LeWM reports for its cube task, the same planners put the cubes in place in up to 94% of `cube-single` and 91% of `cube-double` episodes, against 0% for random actions.

The models can plan and the goals can be reached, yet the benchmark scores 0%.

## Why the benchmark goals fail

**The goal image hides the task.** OGBench draws each goal with the arm back at its rest pose, where it also starts, so the start and goal images differ only in where a cube a few pixels wide sits. To move the cube the arm must leave its rest pose, which makes the frame *less* like the goal. Along the scripted policy's solution, the cost the planner minimizes hardly moves (ranges over the three RoboJEPA encoders):

| along the scripted solution | cube-single | cube-double |
|---|---|---|
| cost of the solved frame, as a share of the start's | 0.91–1.06 | 0.91–0.97 |
| highest cost on the way, as a share of the start's | 1.10–1.16 | 1.08–1.15 |
| steps after which the cost is higher 25 steps later | 34–48% | 33–42% |
| correlation of the cost with the steps left (Spearman) | 0.04–0.26 | 0.43–0.50 |

Solving the task lowers the cost by at most 9%, and on the way it rises by up to 16%, so a planner minimizing it keeps the arm still. A frame 25 steps ahead in a recorded episode usually shows the arm mid-task, which is why the same planners succeed toward it.

**Nearer goals are not enough.** Showing the planner the scripted policy's own frames, 25 steps ahead along its solution and renewed every 50 steps, makes the goal near and shows the arm where it should be. The planners still reach at most 2 of 20 `cube-single` goals: they close the gripper on the way and arrive about 2 cm beside the cube. At 64 × 64 the cube is two pixels wide and the gripper's opening barely shows, so the cost cannot tell a grasp from a near miss.

**LeWAM's policy does not minimize an image distance**, which may be why it is the only method with a success. But one in 20 is within noise, and toward frames 25 steps ahead in recorded episodes it places the cubes in only 44% and 0% of episodes, where the planners reach up to 94% and 91%.

Each animation is one RoboJEPA episode toward a benchmark goal, shown at 384 × 384 beside the goal; the model plans from the same frames at 64 × 64.

<ManipFigure name="play_cube-single_pixels" alt="Planning toward the cube-single goal" replay>OGBench cube-single. The goal moves the red cube to the left; the arm moves, but the cube ends where it started, after 200 steps.</ManipFigure>

<ManipFigure name="play_cube-double_pixels" alt="Planning toward the cube-double goal" replay>OGBench cube-double. The goal swaps the two cubes; after 500 steps both are where they started.</ManipFigure>

<ManipFigure name="play_scene_pixels" alt="Planning toward the scene goal" replay>OGBench scene: cube, drawer, window and buttons. After 750 steps the scene still differs from the goal.</ManipFigure>

<ManipFigure name="play_puzzle-3x3_pixels" alt="Planning toward the puzzle-3x3 goal" replay>OGBench puzzle-3x3. The goal needs a pattern of blue buttons; every button is still red after 500 steps.</ManipFigure>

<ManipFigure name="play_open-drawer_pixels" alt="Planning toward the open-drawer goal" replay>RoboCasa open-drawer, the first held-out kitchen. The goal has the cabinet under the counter open; after 202 steps, one and a half times the demonstration's length, it is still closed.</ManipFigure>

## What the models learn

On 1,024 held-out windows per task, each RoboJEPA model rolls out the true actions for 20 steps from the first frame. **Prediction skill** is one minus its error over the error of copying the first frame forward (0: no better than assuming nothing moves). **Ranked first** is how often the true action sequence scores best of 64 candidates by the distance to the real frame 20 steps later (chance 1.6%): what the planner relies on, without the search.

<ManipFigure name="held_out" alt="Prediction skill and action ranking per task and encoder">Prediction skill and how often the true actions rank first, 20 steps ahead, with 95% bootstrap intervals over windows.</ManipFigure>

| task | suite | skill: pixels | DINOv2 | V-JEPA 2.1 | ranked first: pixels | DINOv2 | V-JEPA 2.1 |
|---|---|---|---|---|---|---|---|
| cube-single | OGBench | **0.62** | 0.51 | 0.48 | **97%** | 88% | 93% |
| cube-double | OGBench | **0.55** | 0.46 | 0.44 | **95%** | 87% | 93% |
| scene | OGBench | **0.56** | 0.49 | 0.45 | 95% | 93% | 95% |
| puzzle-3x3 | OGBench | **0.69** | 0.62 | 0.58 | **99%** | 98% | 98% |
| open-drawer | RoboCasa | **−0.07** | −0.76 | −0.78 | **18%** | 9% | 17% |
| stack-bowls | RoboDojo | 0.18 | 0.24 | **0.25** | 56% | 69% | **75%** |
| push-t | RoboDojo | **0.40** | 0.39 | 0.36 | **81%** | 73% | 81% |
| fold-clothes | RoboDojo | **0.55** | 0.47 | 0.43 | 86% | 82% | 86% |

On seven of eight tasks the models rank the true actions first in 56% to 99% of windows, and raw pixel patches predict as well as or better than the pretrained encoders. RoboCasa is the exception: with 92 demonstrations no encoder beats copying the frame, so its closed loop could not succeed whatever the goal.

<ManipFigure name="demo_robodojo" alt="Held-out RoboDojo demonstrations of stack-bowls, push-T and fold-clothes" replay>A held-out demonstration of each RoboDojo task, from the head camera; the models see these frames at 64 × 64.</ManipFigure>

## Summary

- **Benchmark success is 0%** for every planner on OGBench cube-single, cube-double, scene, puzzle-3x3 and RoboCasa open-drawer. LeWAM's policy reaches 5% on each cube task.
- **The evaluation is sound:** the scripted solutions and recorded demonstrations succeed through the same code, and observations match the training frames.
- **On OGBench the models are not the bottleneck:** they predict the effect of actions and reach goals taken from recorded episodes. On RoboCasa they are: 92 demonstrations are too few.
- **The goal is:** the benchmark's goal image shows the arm at rest and a cube a few pixels away, so the distance to it barely falls when the task is solved, and at 64 × 64 it cannot show whether the gripper holds the cube.
- **To move the number,** the cost has to measure progress on the objects: a learned goal-conditioned value, as most of OGBench's own baselines use, sharper frames, or a cost on the objects alone.
- **Limits:** one training seed per model, 64 × 64 pixels, one camera, 10 to 40 episodes per cell, DINO-WM and LeWAM only on the cube tasks, and no closed loop on RoboDojo.

</div>
