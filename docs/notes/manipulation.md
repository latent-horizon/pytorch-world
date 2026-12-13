---
sidebar: false
aside: false
prev: false
next: false
---

<div class="tw-post">

<span class="tw-post__meta">December 2026 · <a href="https://github.com/latent-horizon/pytorch-world/tree/main/experiments/manipulation">code and data</a></span>

# How often a manipulation world model reaches its goal

We trained world models on robot manipulation data and asked one question: given a goal image, how often does the robot get there? On OGBench's cube tasks, three world models with a planner reach **88% to 94%** of `cube-single` goals 25 steps ahead, and the best of them **91%** of `cube-double` goals, where random actions reach none. On the goals OGBench itself uses for evaluation they reach **0%**, although a scripted policy solves those goals in 46 to 92 steps. The models are not the cause. The goal image is: OGBench draws it with the arm back at rest, so it shows little of what has to change, and the distance a planner minimizes barely falls when the goal is solved.

## Success rates

<ManipFigure name="success" alt="Success rates of four world models on three goal tests for cube-single and cube-double">Success rate of four world models on OGBench's two cube tasks, with 95% Wilson intervals. Left: data goals, 25 steps ahead in held-out episodes. Middle: OGBench's goals, approached through a scripted policy's frames. Right: OGBench's goals as given.</ManipFigure>

| task | test (episodes) | random | RoboJEPA | DINO-WM | DINO-WM + joints | LeWAM |
|---|---|---|---|---|---|---|
| cube-single | data goals (32) | 0% | 91% | 88% | **94%** | 44% |
| | oracle frames (20) | | 0% | 0% | **10%** | 5% |
| | OGBench goals (20) | 0% | 0% | 0% | 0% | **5%** |
| cube-double | data goals (32) | 0% | 62% | 72% | **91%** | 0% |
| | oracle frames (20) | | 0% | 0% | 0% | 0% |
| | OGBench goals (20) | 0% | 0% | 0% | 0% | **5%** |

*Data goals* are frames 25 steps ahead in held-out episodes. *OGBench goals* are the benchmark's own evaluation goals. *Oracle frames* are the same goals approached through nearer frames from a scripted policy's solution. [What we tested](#what-we-tested) gives the details.

Three results:

1. **The world models plan to nearby goals.** With a planner, every model reaches at least 88% of `cube-single` goals 25 steps ahead. LeWAM, which acts with a learned policy instead, reaches 44%.
2. **Joint state matters most when two cubes must be placed.** DINO-WM given the robot's joints reaches 91% of `cube-double` goals, against 72% without them.
3. **OGBench's own goals stay out of reach.** No planner reaches one. LeWAM's policy reaches 1 of 20 on each task, which is within noise (95% interval 1% to 24%).

## What we tested

**Tasks.** The closed-loop tests use OGBench's `cube-single` and `cube-double`: a UR5e arm must move one or two cubes to target positions, trained on 1,000 play episodes per task. An episode succeeds when every cube is within 4 cm of its goal position, OGBench's own criterion. Every model sees one camera at 64 × 64 pixels.

**Models.** Each trains for 10,000 updates of 64 windows of the play data:

- **[RoboJEPA](../models/jepa/robojepa.md)**: a transformer predictor over frozen DINOv2 ViT-S/14 features, one token per chunk of five actions.
- **[DINO-WM](../models/dino/dinowm.md)**: the DINO-WM predictor over the same frozen DINOv2 features.
- **DINO-WM + joints**: the same, also given the robot's 14 joint positions (arm and gripper), which it predicts and compares with the goal's.
- **[LeWAM](../models/jepa/lewam.md)**: a world-action model with its own ResNet-18 encoder and a flow-matching policy that outputs actions directly, with no planner.

The first three plan with the same CEM: over the next 25 steps it picks one action per chunk of five, scores 512 candidate plans over 20 iterations by the distance of the predicted final frame to the goal, runs the best plan for ten steps, then plans again.

**Tests.**

- **Data goals**: the simulator is set to a held-out frame, and the goal is the frame 25 steps later in the same episode, chosen so that a cube moves more than 4 cm. The robot gets 50 steps. This is how LeWM evaluates its cube task.
- **OGBench goals**: OGBench's five evaluation goals per task, 4 episodes each, within its step limit (200 for `cube-single`, 500 for `cube-double`).
- **Oracle frames**: the same goals, but the planner is shown the frame OGBench's scripted policy reaches 25 steps further along its own solution, renewed every 50 steps. This makes the goal near and puts the arm where it should be.

## How success falls with distance

The RoboJEPA recipe, with three frozen encoders, on goals 25, 50 and 100 steps ahead. Replaying the recorded actions reaches every goal.

| task | steps ahead | random | pixel patches | DINOv2 | V-JEPA 2.1 | replay |
|---|---|---|---|---|---|---|
| cube-single | 25 | 0% | 47% | **91%** | **91%** | 100% |
| | 50 | 3% | 25% | 31% | **47%** | 100% |
| | 100 | 0% | 31% | **38%** | **38%** | 100% |
| cube-double | 25 | 0% | 59% | 69% | **75%** | 100% |
| | 50 | 3% | 31% | 34% | **53%** | 100% |
| | 100 | 0% | 9% | **16%** | **16%** | 100% |

Success halves from 25 to 50 steps and keeps falling: 100 steps ahead it is 31% to 38% on `cube-single` and 9% to 16% on `cube-double`. The pretrained encoders plan better than raw pixel patches, although pixels predict held-out frames better ([below](#what-the-models-learn)): a lower prediction error does not make a better cost to plan with. A second evaluation of the DINOv2 model on `cube-double` reached 62% instead of 69% (20 against 22 of 32), so differences of a few episodes are noise.

## Why OGBench's goals fail

**The goals are close.** OGBench's scripted policy, the one that collected the play data, solves all 40 evaluation episodes, in a median of 46 steps on `cube-single` and 92 on `cube-double`. That is as close as the goals from the data. The 200 and 500 steps are OGBench's budget, not the distance.

**The goal image hides the task.** OGBench draws each goal with the arm back at its rest pose, where it also starts. The start and goal images then differ only in where a cube a few pixels wide sits. To move the cube the arm must leave its rest pose, which makes the current frame *less* like the goal. Along the scripted policy's solution, the cost the planner minimizes hardly moves (ranges over three encoders):

| along the scripted solution | cube-single | cube-double |
|---|---|---|
| steps to solve (median) | 46 | 92 |
| cost of the solved frame, as a share of the start's | 0.91–1.06 | 0.91–0.97 |
| highest cost on the way, as a share of the start's | 1.10–1.16 | 1.08–1.15 |
| steps after which the cost is higher 25 steps later | 34–48% | 33–42% |
| correlation of the cost with the steps left (Spearman) | 0.04–0.26 | 0.43–0.50 |

Solving the task lowers the cost by at most 9%, and on the way it rises by up to 16%. A planner that minimizes it keeps the arm still. A goal from the data is the same episode a few seconds later, usually with the arm mid-task, so there moving toward the cube lowers the cost.

**Nearer goals are not enough.** Giving the planner the scripted policy's frames as goals removes both problems, yet success stays at 0% to 10%. In a recorded RoboJEPA episode the planner closes the gripper on the way and arrives about 2 cm beside the cube. At 64 × 64 the cube is two pixels wide and the gripper's opening barely shows, so the cost cannot tell a grasp from a near miss. The joint state shows the gripper, and with it DINO-WM reaches 2 of 20 `cube-single` episodes, the only planner to reach any.

**Joint state cannot help on OGBench's goals as given.** OGBench's goals come as images only; their joint state would be the rest pose, which says nothing about the cubes. So DINO-WM + joints plans by the image alone there, and reaches none.

**LeWAM succeeds rarely, and differently.** It is the only method to reach an OGBench goal on each task; on `cube-double` it is the goal the scripted policy solves fastest, in 37 steps. But one in 20 is within noise, and the same policy reaches only 44% and 0% of the goals from the data, where the planners reach 62% to 94%.

Each animation is one episode toward an OGBench goal, shown at 384 × 384 beside the goal, while the model plans from the same frames at 64 × 64.

<ManipFigure name="play_cube-single_pixels" alt="Pixel model planning toward the cube-single goal" replay>OGBench cube-single. The goal moves the red cube to the left; the arm moves, but the cube ends where it started, after 200 steps.</ManipFigure>

<ManipFigure name="play_cube-double_pixels" alt="Pixel model planning toward the cube-double goal" replay>OGBench cube-double. The goal swaps the two cubes; after 500 steps both are where they started.</ManipFigure>

## Other tasks

The same recipe ran on three more OGBench tasks, RoboCasa and RoboDojo. Their benchmark goals give the same answer: 0% for every encoder.

| benchmark goals | episodes | random | pixel patches | DINOv2 | V-JEPA 2.1 | replay |
|---|---|---|---|---|---|---|
| OGBench cube-single | 40 | 0% | 0% | 0% | 0% | |
| OGBench cube-double | 40 | 0% | 0% | 0% | 0% | |
| OGBench scene | 40 | 0% | 0% | 0% | 0% | |
| OGBench puzzle-3x3 | 40 | 0% | 0% | 0% | 0% | |
| RoboCasa open-drawer | 10 | 0% | 0% | 0% | 0% | **100%** |

With 0 successes, the 95% interval is 0% to 9% for 40 episodes and 0% to 28% for 10. RoboCasa restores ten held-out kitchens and uses the final frame of each demonstration as the goal, judged by RoboCasa's own success check; replaying the demonstrations opens all ten drawers, so the scenes are solvable. With only 92 demonstrations the RoboCasa models do not learn what the actions do ([below](#what-the-models-learn)). RoboDojo scores policies only in its own Isaac Sim client, so it has no closed loop here.

<ManipFigure name="play_scene_pixels" alt="Pixel model planning toward the scene goal" replay>OGBench scene: cube, drawer, window and buttons. After 750 steps the scene still differs from the goal.</ManipFigure>

<ManipFigure name="play_puzzle-3x3_pixels" alt="Pixel model planning toward the puzzle-3x3 goal" replay>OGBench puzzle-3x3. The goal needs a pattern of blue buttons; every button is still red after 500 steps.</ManipFigure>

<ManipFigure name="play_open-drawer_pixels" alt="Pixel model planning toward the open-drawer goal" replay>RoboCasa open-drawer, the first held-out kitchen. The goal has the cabinet under the counter open; after 202 steps, one and a half times the demonstration's length, it is still closed.</ManipFigure>

## The planner decides whether anything works

Our first planner reached no goal: 0 of 170 benchmark episodes per encoder, and 0% to 3% of `cube-single` goals 25 steps ahead. It drew each of the 25 actions independently with a standard deviation of 1, and refined 128 samples over 5 iterations.

We planned open loop toward the same 32 `cube-single` goals, ran each plan in the simulator, and compared the cost the model predicted with the cost of the frame the robot actually reached (pixel model):

| actions | predicted cost | cost reached | success |
|---|---|---|---|
| recorded | 0.066 | 0.050 | 100% |
| first planner | 0.129 | 0.256 | 0% |
| first planner, 512 samples, 20 iterations | 0.070 | 0.203 | 3% |
| one action held per chunk, std 0.5 | 0.111 | 0.243 | 0% |
| held, std 0.5, 512 samples, 20 iterations | 0.054 | 0.193 | 25% |

On the recorded actions the prediction matches what happens. A larger search finds plans the model rates as well as the recorded ones, yet they end two to four times further from the goal: the search exploits the model's errors on actions unlike its training data. OGBench's play actions are smooth (standard deviation 0.3 to 0.65 per dimension, changing by 0.11 to 0.19 per step), while independent draws with a standard deviation of 1 are jittery. Holding one action per chunk at the data's scale, with the larger search, reaches 25% open loop. Replanning every ten steps takes that to the 47% to 91% of the closed-loop table.

## What the models learn

Before planning, we checked the models on 1,024 held-out windows per task across eight tasks, three suites and three robots. Each encoder is frozen under the same RoboJEPA predictor: raw 8 × 8 pixel patches, DINOv2 ViT-S/14 at 112 × 112, or V-JEPA 2.1 ViT-B/16 at 128 × 128. From the first frame the model rolls out the true actions for 20 steps. We report:

- **prediction skill**: one minus the model's error over the error of copying the first frame forward (0: no better than assuming nothing moves);
- **action ranking**: how often the true action sequence scores best of 64 candidates (chance 1.6%). This is what the planner relies on, without the search.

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

- **The models learn what the actions do.** On seven of eight tasks they rank the true actions first in 56% to 99% of windows.
- **Raw pixels predict as well or better** on seven of eight tasks. Only the cluttered two-arm `stack_bowls` favours the pretrained encoders.
- **92 RoboCasa demonstrations are not enough.** No encoder beats copying the frame, and the pretrained ones ignore the actions. That explains RoboCasa's 0% in closed loop.

<ManipFigure name="demo_robodojo" alt="Held-out RoboDojo demonstrations of stack-bowls, push-T and fold-clothes" replay>A held-out demonstration of each RoboDojo task, from the head camera; the models see these frames at 64 × 64.</ManipFigure>

## Summary

- **Goals 25 steps ahead:** 88% to 94% on `cube-single` for every planner, and 62% to 91% on `cube-double`. Random actions reach 0%.
- **Joint state** lifts `cube-double` from 72% to 91%.
- **Distance:** success falls to 9% to 38% at 100 steps.
- **OGBench's own goals:** 0% for every planner, though they are as close as the data goals. Their goal images show the arm at rest, so the goal cost barely falls when the task is solved. LeWAM's policy reaches 1 of 20 per task.
- **The planner matters as much as the model:** searching jittery, full-range actions reached nothing; actions at the data's scale reach 91%.
- **To move the benchmark number**, the cost has to see the cube and the gripper: sharper frames, or a learned cost of progress, rather than pixel distance to a goal image.
- **Limits:** one training seed per model, 64 × 64 pixels, one camera, 20 to 40 episodes per OGBench test, goals from the data only for the cube tasks, and no closed loop on RoboDojo.

</div>
