---
sidebar: false
aside: false
prev: false
next: false
---

<div class="tw-post">

<span class="tw-post__meta">December 2026 · <a href="https://github.com/latent-horizon/pytorch-world/tree/main/experiments/manipulation">code and data</a></span>

# What a manipulation world model learns, and why it still does not plan

We trained one world model recipe on eight robot manipulation tasks from three suites and three robots, and tested it in two ways: on held-out data, where we know what happened, and in closed loop, where it has to reach a goal image. On held-out data the models learn the effect of the robot's actions: on seven of the eight tasks they rank the true action sequence first out of 64 candidates in 56% to 99% of windows, against 1.6% by chance. In closed loop no model reaches any of its 170 goals. Raw pixel patches predict as well as or better than frozen DINOv2 and V-JEPA 2.1 features on seven of the eight tasks.

## Tasks

| suite | robot | tasks | training data | closed loop |
|---|---|---|---|---|
| [OGBench](../environments/index.md#ogbench) | UR5e | cube-single, cube-double, scene, puzzle-3x3 | 1,000 play episodes | 5 goals × 8 episodes |
| [RoboCasa](../environments/index.md#robocasa) | mobile Franka | open-drawer | 92 demonstrations | 10 kitchens |
| [RoboDojo](../environments/index.md#robodojo) | two ARX X5 arms | stack-bowls, push-t, fold-clothes | 90 demonstrations each | none |

Held out are OGBench's 100 validation episodes and the last ten demonstrations of each RoboCasa and RoboDojo task. OGBench's closed loop uses its five evaluation goals, each given 200 to 750 steps. RoboCasa's restores the kitchens and initial states of the held-out demonstrations, uses their final frames as goals and judges them with RoboCasa's own success check. RoboDojo scores policies only in its own Isaac Sim client, so it has no closed loop here. Every model sees one camera at 64 × 64 pixels and no proprioception. RoboDojo's joint targets are used as offsets from the current joint state, scaled to [−1, 1].

## Setup

The model is [RoboJEPA](../models/jepa/robojepa.md): a frame-causal transformer predictor (256-d, depth 6) over an 8 × 8 grid of frozen encoder features, one token per chunk of five actions, trained with teacher forcing and a two-step rollout loss. Only the frozen encoder changes:

- **pixel patches**: the raw 8 × 8 pixel patches of the 64 × 64 frame;
- **DINOv2 ViT-S/14**, at 112 × 112;
- **V-JEPA 2.1 ViT-B/16**, at 128 × 128, the encoder RoboJEPA was designed for.

Each model trains for 10,000 updates of 64 windows of four frames, five steps apart: about 28 minutes on one GB10 with pixels, 45 with DINOv2 and 50 to 96 with V-JEPA 2.1. Each cell is one training seed. The planner is CEM over five chunks (25 steps) with 128 samples, 16 elites and 5 iterations, toward the encoded goal image; the robot runs two chunks, then the planner looks again.

## Held-out tests

On 1,024 held-out windows of five frames per task, the model starts from the first frame and rolls out the true actions. Two numbers come from it, both four chunks (20 steps) ahead:

- **prediction skill**: one minus the model's latent error over the error of copying the first frame forward. Zero means no better than assuming nothing moves. It is a ratio within each encoder's own latent space, so the encoders can be compared.
- **action ranking**: the true action sequence and those of 63 other held-out windows are rolled out from the same frame, and the model scores each by the latent distance to the real frame 20 steps later. We report how often the true sequence scores best. This is what CEM relies on, without the search.

<ManipFigure name="held_out" alt="Prediction skill and action ranking per task and encoder">Prediction skill and how often the true actions rank first, 20 steps ahead. Bars are 95% bootstrap intervals over windows; most are narrower than the markers.</ManipFigure>

| task | skill: pixels | DINOv2 | V-JEPA 2.1 | ranked first: pixels | DINOv2 | V-JEPA 2.1 |
|---|---|---|---|---|---|---|
| cube-single | **0.62** | 0.51 | 0.48 | **97%** | 88% | 93% |
| cube-double | **0.55** | 0.46 | 0.44 | **95%** | 87% | 93% |
| scene | **0.56** | 0.49 | 0.45 | 95% | 93% | 95% |
| puzzle-3x3 | **0.69** | 0.62 | 0.58 | **99%** | 98% | 98% |
| open-drawer | **−0.07** | −0.76 | −0.78 | **18%** | 9% | 17% |
| stack-bowls | 0.18 | 0.24 | **0.25** | 56% | 69% | **75%** |
| push-t | **0.40** | 0.39 | 0.36 | **81%** | 73% | 81% |
| fold-clothes | **0.55** | 0.47 | 0.43 | 86% | 82% | 86% |

**The models learn what the actions do.** On OGBench, `push_T` and `fold_clothes`, every encoder ranks the true actions first in at least 73% of windows. Given another window's actions instead of the true ones, the pixel model's error 20 steps ahead grows by 87% to 204% on these tasks: its predictions depend on the actions, not only on the scene.

**Raw pixels are as good or better, except where the scene is cluttered.** Pixel patches have the highest prediction skill on seven of the eight tasks. In ranking they beat DINOv2 on the same seven, and V-JEPA 2.1 beats them by more than a point only on `stack_bowls`. There, with three bowls and two arms in a wide head-camera view, both pretrained encoders predict better (0.24 and 0.25 against 0.18) and rank better (69% and 75% against 56%). At 64 × 64 pixels and with tens of thousands of training windows, the pretrained features add little the predictor cannot learn from pixels.

**92 demonstrations of a kitchen are not enough.** On RoboCasa no encoder predicts better than copying the frame. With DINOv2 and V-JEPA 2.1 the error is 76% to 78% worse than copying, and another window's actions raise it by only 2% to 3%: the predictor has learned the average change of the scene and ignores the actions. Pixels do least badly, and still rank the true actions first in only 18% of windows. RoboDojo also has 90 demonstrations per task, but they hold 41,550 steps of `stack_bowls` on one table, against 18,566 steps for RoboCasa spread over kitchens that each differ in layout and style. OGBench has a million steps per task.

## Closed loop

| task | random | pixels | DINOv2 | V-JEPA 2.1 | demonstration replay |
|---|---|---|---|---|---|
| cube-single | 0 / 40 | 0 / 40 | 0 / 40 | 0 / 40 | |
| cube-double | 0 / 40 | 0 / 40 | 0 / 40 | 0 / 40 | |
| scene | 0 / 40 | 0 / 40 | 0 / 40 | 0 / 40 | |
| puzzle-3x3 | 0 / 40 | 0 / 40 | 0 / 40 | 0 / 40 | |
| open-drawer | 0 / 10 | 0 / 10 | 0 / 10 | 0 / 10 | 10 / 10 |

No model reaches a single goal, with any encoder. Replaying the demonstrations solves all ten RoboCasa kitchens, so the restored scenes are solvable and the success check works.

The gap between the two tests is the finding. Ranking 64 recorded action sequences 20 steps ahead is an easy test: the alternatives come from other moments of the data, so most of them move the arm somewhere visibly different. Reaching an OGBench goal means moving a cube, flipping a switch or pressing buttons in the right order over 200 to 750 steps, which the planner must find among continuous actions it searches 25 steps at a time, with a cost that compares whole images. Telling the true action apart from other recorded ones does not make the latent distance to a goal that far away a useful guide. A likely reason, which we did not measure here, is that the distance is dominated by where the arm is, a large part of the picture, rather than by where a small cube is.

## Summary

- One recipe, eight tasks, three robots: on held-out data a RoboJEPA ranks the true action sequence first out of 64 in 56% to 99% of windows on seven tasks (chance 1.6%), and its predictions depend on the actions.
- Raw 8 × 8 pixel patches predict better than frozen DINOv2 and V-JEPA 2.1 features on seven of eight tasks, in a third to a half of the training time of V-JEPA 2.1. Only the cluttered two-arm `stack_bowls` favours the pretrained encoders.
- With 92 RoboCasa demonstrations, no encoder predicts better than copying the frame; the pretrained ones ignore the actions.
- In closed loop no model reaches any of the 170 goals, with any encoder. Learning what an action does, tested 20 steps ahead against recorded alternatives, is far from planning to a goal hundreds of steps away with an image-distance cost.
- Limits: one training seed per cell, 64 × 64 pixels, one camera, no proprioception, and no closed loop on RoboDojo.

</div>
