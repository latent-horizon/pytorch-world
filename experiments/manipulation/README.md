# Visual planning on five control and manipulation tasks

This pilot measures whether a learned dynamics model can choose a better four-action sequence than image retrieval alone. The same six policies run on 100 paired start and goal images per task. Training uses one seed. The results describe this offline planning protocol and cannot establish a ranking of the original agents at paper scale.

## Results

Successes per 100 held-out starts on Modal. BC denotes behavior cloning.

| Task | LeWAM | RoboJEPA | DreamerV3 | BC | Nearest | Zero |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Reacher Easy | 48 | 41 | 56 | 62 | 67 | 0 |
| Push-T | 0 | 2 | 1 | 1 | 0 | 0 |
| PushCube | 1 | 3 | 31 | 94 | 80 | 0 |
| PickCube | 0 | 0 | 0 | 0 | 0 | 0 |
| OGBench Cube | 2 | 0 | 16 | 38 | 41 | 0 |

The paired counts below show **gains / losses** relative to Nearest. A gain means only the model solved that start in the pair. A loss means only Nearest solved it.

| Task | LeWAM | RoboJEPA | DreamerV3 |
| --- | ---: | ---: | ---: |
| Reacher Easy | 11 / 30 | 5 / 31 | 11 / 22 |
| Push-T | 0 / 0 | 2 / 0 | 1 / 0 |
| PushCube | 0 / 79 | 1 / 78 | 8 / 57 |
| PickCube | 0 / 0 | 0 / 0 | 0 / 0 |
| OGBench Cube | 1 / 40 | 0 / 41 | 5 / 30 |

On PushCube, all three models frequently lost successes when choosing among the same proposals available to Nearest. This isolates a problem with the ranking strategy in this setting. The comparison cannot separate errors in dynamics prediction from errors in using four-step latent distance to a distant goal. On PickCube even the direct baselines failed, so these results provide no evidence that changing the ranking alone would solve it.

## Tasks and scoring

| Registered environment | Goal source | First hit | Action limit |
| --- | --- | --- | ---: |
| `DMControl/reacher-easy` | Two-link feedback controller | First positive native reward | 100 |
| `PushT-v0` | 25 steps of the built-in exploration policy from a random reset | Joint pusher and block position error below 2 cm and angle error below 20° | 50 |
| `ManiSkill/PushCube-v1` | Panda end-effector waypoints | Native cube-in-region success | 50 |
| `ManiSkill/PickCube-v1` | Panda grasp, lift and placement waypoints | Native placement and robot stillness | 50 |
| `OGBench/visual-cube-single-play-v0` | OGBench Markov cube oracle | Native object-position success | 100 |

Each case uses the last RGB frame of a separate reference rollout as the visual goal. Only the demonstration generator uses simulator coordinates. The evaluated policies receive the current RGB frame and goal RGB frame. They never receive held-out reference actions, intermediate frames, simulator state or future rewards. The reference length is logged for auditing.

Reacher has no native episode success flag. Its first hit is a diagnostic, distinct from the full-episode return in [DreamerV3](https://arxiv.org/abs/2301.04104). Push-T uses the repository’s MuJoCo implementation with the fixed target hidden. OGBench splits cases equally across the five native single-cube tasks and uses the native cube criterion. [LeWAM](https://arxiv.org/abs/2610.12818) also checks the end effector in its short-horizon cube study. The two ManiSkill tasks are additional shared tests. [RoboJEPA](https://arxiv.org/abs/2610.10515) uses custom RoboCasa tasks, including a closed-gripper push.

## Matched comparison

For each task, collect 100 training trajectories and 100 held-out cases. Training seeds start at 0 and evaluation seeds at 10,000. Each slot retries in increments of 100 within its own split. The generator skips initially solved Reacher starts, Push-T trajectories with less than 2 cm of block displacement, failed reference rollouts and training trajectories shorter than four actions. This conditions the evaluation on reference-solvable goals. It does not remove cases based on any evaluated policy’s behavior.

Reacher needed eight replacements in training and four in evaluation. Push-T needed three in evaluation. All other slots used the first seed. Training produced 1,543 Reacher, 2,200 Push-T, 1,094 PushCube, 2,187 PickCube and 4,299 OGBench windows.

All policies share a recorded initial observation. Push-T regenerates the seeded pose and checks the state for equality, allowing at most one level of 8-bit RGB variation in a fresh render. OGBench settles the goal with random actions that can change the arm controls even under a fixed reset seed. The runner checks the initial pose and target, then restores the recorded MuJoCo data before each policy acts. Subsequent observations come directly from the simulator.

All learned methods see the same 64 × 64 RGB observations and 1,000 minibatches of 32 four-transition windows drawn with seed 0. Each uses AdamW with learning rate 0.0005, weight decay 0.001 and gradient norm clipping at 1. The training sampler includes the final transition and never crosses resets. Each policy executes up to four actions before replanning. The scorer checks success after every action and stops at the first hit or time limit.

- **Zero** always outputs zero control. **BC** trains a convolutional network to regress action chunks from current and goal images.
- **Nearest** averages each 4 × 4 pixel cell and ranks all training windows by squared image distance on the current and goal views together. It executes the closest window.
- **LeWAM, RoboJEPA and DreamerV3** predict the result of the closest 32 windows and minimize their own final latent distance to the goal. Ties favor the closer retrieval. Every model starts its prediction from the current image. No model gets additional online interactions.
- **LeWAM** trains its joint flow and prediction objectives. The comparison uses the dynamics branch to score the shared proposals. **RoboJEPA** resizes to 56 × 56 for a frozen pretrained DINOv2 ViT-S/14 patch encoder, a source of extra visual pretraining. **DreamerV3** trains its recurrent world model on the same trajectories and compares categorical latents. Its online actor-critic is outside this pilot.

[Episode records](episodes.csv) contain one row per paired case, with reset seed, OGBench task ID, the first 16 hex digits of the SHA-256 hashes of the initial and goal RGB tensors, reference length and each policy’s success flag, action count and summed reward up to stopping. Rewards have different meanings across tasks.

## Reproduce

Use Python 3.11 with the repository installed. Install the relevant simulator extra and torchvision. The first run downloads DINOv2 ViT-S/14 via Torch Hub. Run from the repository root with one of the environment IDs above.

```bash
python -m experiments.manipulation.run DMControl/reacher-easy --output reacher.csv
```

A small end-to-end check uses `--demos 5 --starts 5 --updates 1`. ManiSkill uses CPU physics and requires a working Vulkan renderer. Use `--device cuda` for training on a GPU. The Modal runs used CPU and `MUJOCO_GL=osmesa` for Reacher, a T4 with `MUJOCO_GL=egl` for Push-T and OGBench, and a T4 with Vulkan for ManiSkill.

The runs used PyTorch 2.8.0, torchvision 0.23.0, MuJoCo 4.1.0, dm_control 1.0.53, mani_skill 3.0.1 and ogbench 1.2.2. The DINOv2 checkpoint SHA-256 was `b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9`. Rendering and upstream OGBench goal settling can vary across runs. Pairing is checked within a run.
