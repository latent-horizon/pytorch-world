---
sidebar: false
aside: false
prev: false
next: false
---

<div class="tw-post">

<span class="tw-post__meta">December 2026 · <a href="https://github.com/latent-horizon/pytorch-world/tree/main/experiments/manipulation">code and data</a></span>

# What a manipulation world model learns, and how far it plans

We trained one world model recipe on eight robot manipulation tasks from three suites and three robots, and tested it in two ways: on held-out data, where we know what happened, and in closed loop, where it has to reach a goal image. On held-out data the models learn the effect of the robot's actions: on seven of the eight tasks they rank the true action sequence first out of 64 candidates in 56% to 99% of windows, against 1.6% by chance. Raw pixel patches predict as well as or better than frozen DINOv2 and V-JEPA 2.1 features on seven of the eight tasks. In closed loop our first planner reached no goal at all. The model was not the cause: the planner searched actions unlike any in the training data, where the model's predictions are wrong. Holding one action per chunk at the data's scale, with a larger search, reaches 91% of cube goals 25 steps away with DINOv2 and V-JEPA 2.1 features, against 0% for random actions. OGBench's own goals stay at 0% for every planner, although OGBench's scripted oracle solves them in 46 to 92 steps: their goal images show the arm at rest and a cube a few pixels from where it started, and the cost the planner minimizes barely falls when the goal is solved. Giving DINO-WM the robot's joint state helps on two-cube goals from the data (91% against 72%) but not on OGBench's goals, and LeWAM's learned policy reaches 1 of 20 on each cube task. RoboCasa's kitchens stay at 0% too.

## Tasks

| suite | robot | tasks | training data | closed loop |
|---|---|---|---|---|
| [OGBench](../environments/index.md#ogbench) | UR5e | cube-single, cube-double, scene, puzzle-3x3 | 1,000 play episodes | 5 goals × 8 episodes |
| [RoboCasa](../environments/index.md#robocasa) | mobile Franka | open-drawer | 92 demonstrations | 10 kitchens |
| [RoboDojo](../environments/index.md#robodojo) | two ARX X5 arms | stack-bowls, push-t, fold-clothes | 90 demonstrations each | none |

Held out are OGBench's 100 validation episodes and the last ten demonstrations of each RoboCasa and RoboDojo task. OGBench's closed loop uses its five evaluation goals, each given 200 to 750 steps. RoboCasa's restores the kitchens and initial states of the held-out demonstrations, uses their final frames as goals and judges them with RoboCasa's own success check. RoboDojo scores policies only in its own Isaac Sim client, so it has no closed loop here. Every model sees one camera at 64 × 64 pixels; only one model, in the comparison of [Why the benchmark goals fail](#why-the-benchmark-goals-fail), also sees the robot's joints. RoboDojo's joint targets are used as offsets from the current joint state, scaled to [−1, 1].

<ManipFigure name="demo_robodojo" alt="Held-out RoboDojo demonstrations of stack-bowls, push-T and fold-clothes" replay>A held-out demonstration of each RoboDojo task, from the head camera; the models see these frames at 64 × 64.</ManipFigure>

## Setup

The model is [RoboJEPA](../models/jepa/robojepa.md): a frame-causal transformer predictor (256-d, depth 6) over an 8 × 8 grid of frozen encoder features, one token per chunk of five actions, trained with teacher forcing and a two-step rollout loss. Only the frozen encoder changes:

- **pixel patches**: the raw 8 × 8 pixel patches of the 64 × 64 frame;
- **DINOv2 ViT-S/14**, at 112 × 112;
- **V-JEPA 2.1 ViT-B/16**, at 128 × 128, the encoder RoboJEPA was designed for.

Each model trains for 10,000 updates of 64 windows of four frames, five steps apart: about 28 minutes on one GB10 with pixels, 45 with DINOv2 and 50 to 96 with V-JEPA 2.1. Each cell is one training seed. The planner is CEM toward the encoded goal image over five chunks (25 steps): it chooses one action per chunk and holds it for the chunk's five steps, starts from a standard deviation of 0.5, and refines 512 samples over 20 iterations, keeping 64 elites. The robot runs two chunks, then the planner looks again. Our first planner, the one that failed, is described in [Why the first planner failed](#why-the-first-planner-failed).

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

## Planning to a goal

We test closed loop at two distances. **Goals from the data**: the simulator is set to the state of a held-out OGBench frame, and the goal is the frame 25, 50 or 100 steps later in the same episode, chosen so that a cube moves more than 4 cm on the way. The robot gets twice as many steps, and an episode succeeds when every cube is within 4 cm of its goal position, OGBench's own criterion. LeWM evaluates its cube task this way, with goals 25 steps ahead; the test needs the cubes' positions, so it covers `cube-single` and `cube-double`, 32 goals each. **The benchmarks' own goals**: OGBench's five evaluation goals per task, 8 episodes each, given 200 to 750 steps, and RoboCasa's ten held-out kitchens toward the final frames of their demonstrations, judged by RoboCasa's success check. Replay runs the recorded actions.

| goals from the data | steps ahead | random | pixels | DINOv2 | V-JEPA 2.1 | replay |
|---|---|---|---|---|---|---|
| cube-single | 25 | 0% | 47% | **91%** | **91%** | 100% |
| | 50 | 3% | 25% | 31% | **47%** | 100% |
| | 100 | 0% | 31% | **38%** | **38%** | 100% |
| cube-double | 25 | 0% | 59% | 69% | **75%** | 100% |
| | 50 | 3% | 31% | 34% | **53%** | 100% |
| | 100 | 0% | 9% | **16%** | **16%** | 100% |

**The models plan to goals a few seconds away.** With 25 steps to cover, DINOv2 and V-JEPA 2.1 move the cube to within 4 cm of its goal in 29 of 32 episodes on `cube-single`, and in 22 and 24 of 32 on `cube-double`, where both cubes must end in place. Random actions reach none. Success falls with distance: 100 steps away it is 31% to 38% on `cube-single` and 9% to 16% on `cube-double`. Here the pretrained encoders lead, unlike on the held-out tests, where pixels predicted best: a lower prediction error does not make a better cost to plan with.

| benchmark goals | episodes | random | pixels | DINOv2 | V-JEPA 2.1 | replay | 95% interval of 0% |
|---|---|---|---|---|---|---|---|
| cube-single | 40 | 0% | 0% | 0% | 0% | | 0–9% |
| cube-double | 40 | 0% | 0% | 0% | 0% | | 0–9% |
| scene | 40 | 0% | 0% | 0% | 0% | | 0–9% |
| puzzle-3x3 | 40 | 0% | 0% | 0% | 0% | | 0–9% |
| open-drawer | 10 | 0% | 0% | 0% | 0% | **100%** (72–100%) | 0–28% |

**The benchmarks' own goals stay out of reach.** No encoder reaches one of OGBench's evaluation goals or opens one RoboCasa drawer, with either planner. Replaying the demonstrations solves all ten kitchens, so the restored scenes are solvable and the success check works. OGBench's cube goals are no further than the goals from the data; [Why the benchmark goals fail](#why-the-benchmark-goals-fail) shows what differs.

Each animation is one episode of the pixel-patch model with the first planner, toward a benchmark goal: the goal beside the robot's camera, shown at 384 × 384, while the model plans from the same frames at 64 × 64. The final planner fails these goals too.

<ManipFigure name="play_cube-single_pixels" alt="Pixel model planning toward the cube-single goal" replay>OGBench cube-single. The goal moves the red cube to the left; the arm moves, but the cube ends where it started, after 200 steps.</ManipFigure>

<ManipFigure name="play_cube-double_pixels" alt="Pixel model planning toward the cube-double goal" replay>OGBench cube-double. The goal swaps the two cubes; after 500 steps both are where they started.</ManipFigure>

<ManipFigure name="play_scene_pixels" alt="Pixel model planning toward the scene goal" replay>OGBench scene: cube, drawer, window and buttons. After 750 steps the scene still differs from the goal.</ManipFigure>

<ManipFigure name="play_puzzle-3x3_pixels" alt="Pixel model planning toward the puzzle-3x3 goal" replay>OGBench puzzle-3x3. The goal needs a pattern of blue buttons; every button is still red after 500 steps.</ManipFigure>

<ManipFigure name="play_open-drawer_pixels" alt="Pixel model planning toward the open-drawer goal" replay>RoboCasa open-drawer, the first held-out kitchen; replaying its demonstration opens the cabinet. The goal, the demonstration's final frame, has the cabinet under the counter open; after 202 steps, one and a half times the demonstration's length, it is still closed.</ManipFigure>

## Why the benchmark goals fail

We ran OGBench's scripted cube oracle, the policy that collected the play data, on four episodes of each of the five evaluation goals of `cube-single` and `cube-double` (`oracle.py`), pointing it at one cube at a time.

**The goals are not far.** The oracle solves all 40 episodes, in a median of 46 steps on `cube-single` and 92 on `cube-double`: as far as the goals from the data. The 200 and 500 steps are OGBench's budget, not the distance.

**The goal image hides the task.** OGBench renders each goal with the arm back at its rest pose, where it also starts, so the start and the goal differ only in where a cube a few pixels wide sits. Along the oracle's solution, the RoboJEPA goal cost hardly moves (ranges over the three encoders):

| along the oracle's solution | cube-single | cube-double |
|---|---|---|
| oracle steps (median) | 46 | 92 |
| cost of the solved frame, as a share of the start's | 0.91–1.06 | 0.91–0.97 |
| highest cost on the way, as a share of the start's | 1.10–1.16 | 1.08–1.15 |
| steps after which the cost is higher 25 steps later | 34–48% | 33–42% |
| Spearman correlation of the cost with the steps left | 0.04–0.26 | 0.43–0.50 |

To move a cube the arm must leave its rest pose, which makes the frame less like the goal; a planner minimizing the distance to the goal image keeps the arm still. A goal from the data is the same episode a few seconds later, usually with the arm mid-task, so there moving the arm toward the cube lowers the cost.

**Closer goals are not enough.** Giving the planner the oracle's frame 25 steps further along its solution as the goal, renewed every 50 steps, removes both problems: the goal is near and shows the arm where it should be. The DINOv2 RoboJEPA still reaches none of 20 `cube-single` episodes. In a recorded episode it closes the gripper on the way and arrives about 2 cm beside the cube. At 64 × 64 the cube is two pixels and the gripper's opening barely shows, so the cost does not tell a grasp from a near miss.

**Four models on the same tests** (`compare.py`), each trained for 10,000 updates of 64 windows of the play data:

- **RoboJEPA**: the DINOv2 models above, with the same planner;
- **DINO-WM**: the [DINO-WM](../models/dino/dinowm.md) predictor over the same frozen DINOv2 features, planned with the same CEM by squared distance;
- **DINO-WM + joints**: the same, also given the robot's 14 joint positions (arm and gripper), which it predicts and the cost compares with the goal's; OGBench's goals come without them, so there it plans by the image alone;
- **LeWAM**: [LeWAM](../models/jepa/lewam.md) with its own ResNet-18 encoder trained from scratch and a flow-matching policy over ten actions, toward a frame 1 to 100 steps later in the same episode; it acts with its policy, without a planner.

| | test | RoboJEPA | DINO-WM | DINO-WM + joints | LeWAM |
|---|---|---|---|---|---|
| cube-single | goals from the data, 25 steps (32) | 91% | 88% | **94%** | 44% |
| | OGBench's goals, oracle's frames as goals (20) | 0% | 0% | **10%** | 5% |
| | OGBench's goals (20) | 0% | 0% | 0% | **5%** |
| cube-double | goals from the data, 25 steps (32) | 62% | 72% | **91%** | 0% |
| | OGBench's goals, oracle's frames as goals (20) | 0% | 0% | 0% | 0% |
| | OGBench's goals (20) | 0% | 0% | 0% | **5%** |

**The robot's joint state helps on goals from the data, not on OGBench's.** With it, DINO-WM reaches 29 of 32 `cube-double` goals instead of 23; the gain on `cube-single` is 30 against 28. With the oracle's frames as goals it reaches 2 of 20 `cube-single` episodes, the only planner to reach any, and none on `cube-double`. On OGBench's goals as given every planner reaches 0 of 40.

**A learned policy reaches what the planners do not, rarely.** LeWAM reaches one of OGBench's goals on each task; on `cube-double` it is the goal the oracle solves fastest, in 37 steps. One in 20 is within noise (95% interval 1% to 24%), and the same policy reaches only 44% and 0% of the goals from the data, where the planners reach 62% to 94%.

## Why the first planner failed

Our first planner was CEM over five chunks with 128 samples, 16 elites and 5 iterations, drawing each of the 25 actions of a plan independently with a standard deviation of 1. It reached no goal: 0 of 170 benchmark episodes per encoder, and 0% to 3% of `cube-single` goals 25 steps away. Three measurements locate the fault.

**The goal cost tracks the cubes.** Over 4,096 random pairs of held-out `cube-single` frames, the latent distance the planner minimizes has a Spearman correlation of 0.62 to 0.73 with how far the cube moved, and only 0.07 to 0.09 with how far the arm joints moved. The cost points the right way.

**The model is right about real actions and wrong about the planner's.** For the same 32 goals 25 steps away, we planned open loop and ran each plan in the simulator, then compared the cost the model predicted with the cost of the frame the simulator actually reached. For the pixel model:

| actions | predicted cost | cost of the frame reached | goals reached |
|---|---|---|---|
| recorded | 0.066 | 0.050 | 100% |
| first planner | 0.129 | 0.256 | 0% |
| first planner, 512 samples, 20 iterations | 0.070 | 0.203 | 3% |
| one action held per chunk, std 0.5 | 0.111 | 0.243 | 0% |
| held, std 0.5, 512 samples, 20 iterations | 0.054 | 0.193 | 25% |

On the recorded actions the model's prediction is close to what happens. A larger search finds plans the model rates as highly as the recorded ones, yet in the simulator they end two to four times further from the goal: the search exploits the model's errors.

**The planner searched where the data is not.** OGBench's play actions are smooth: per dimension their standard deviation is 0.3 to 0.65, and from one step to the next they change by 0.11 to 0.19. Independent draws with a standard deviation of 1 make jittery plans unlike anything the model was trained on. Holding one action per chunk and starting at a standard deviation of 0.5 keeps the search near the data; with the larger budget it reaches a quarter of the goals open loop, and replanning every two chunks takes that to 47% to 91% in closed loop. V-JEPA 2.1 reached 28% open loop with the larger budget alone, so the search budget does most of the work, and holding the actions helps the pixel and DINOv2 models most.

## Summary

- One recipe, eight tasks, three robots: on held-out data a RoboJEPA ranks the true action sequence first out of 64 in 56% to 99% of windows on seven tasks (chance 1.6%), and its predictions depend on the actions.
- Raw 8 × 8 pixel patches predict better than frozen DINOv2 and V-JEPA 2.1 features on seven of eight tasks, in a third to a half of the training time of V-JEPA 2.1. Only the cluttered two-arm `stack_bowls` favours the pretrained encoders.
- With 92 RoboCasa demonstrations, no encoder predicts better than copying the frame; the pretrained ones ignore the actions.
- In closed loop the planner decides whether anything works. Searching independent, full-range actions exploits the model's errors and reaches no goal; holding one action per chunk at the data's scale with a larger search reaches 91% of `cube-single` goals 25 steps away with DINOv2 or V-JEPA 2.1 features, and 75% on `cube-double`.
- The pretrained encoders plan better than pixels, though pixels predict better: prediction error is not the measure of a planning cost.
- OGBench's own cube goals are as close as the goals from the data (46 and 92 oracle steps), but their goal images show the arm at rest and a cube a few pixels away; the goal cost hardly falls when the goal is solved, and no planner reaches one, with or without the robot's joint state. LeWAM's policy reaches 1 of 20 on each cube task. RoboCasa's kitchens stay at 0%.
- The robot's joint state lifts DINO-WM from 72% to 91% of `cube-double` goals from the data.
- Limits: one training seed per cell, 64 × 64 pixels, one camera, proprioception in one comparison only, 20 episodes per OGBench test, goals from the data only for the cube tasks, and no closed loop on RoboDojo.

</div>
