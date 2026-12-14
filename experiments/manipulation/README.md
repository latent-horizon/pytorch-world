# Visual planning on five control and manipulation tasks

The three offline pilots use 100 demonstrations, one training seed and 100 held-out starts per task. Each model gets 1,000 updates. The release check and online DreamerV3 experiment use different data and appear separately.

## Corrected control

[Results by seed](corrected.csv) include the six policies on each case. Success counts use the first hit before or on the final allowed action. BC means behavior cloning.

| Task | LeWAM | RoboJEPA | DreamerV3 | BC | Nearest | Zero |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Reacher Easy | 73 | 31 | 55 | 61 | 67 | 0 |
| Push-T | 7 | 2 | 0 | 1 | 0 | 0 |
| PushCube | 66 | 1 | 0 | 94 | 80 | 0 |
| PickCube | 3 | 0 | 0 | 1 | 0 | 0 |
| OGBench Cube | 16 | 0 | 0 | 37 | 42 | 0 |

The previous and corrected runs have matching start and goal hashes on 400 cases. OGBench retained the same seeds, task IDs and reference lengths, but both RGB hashes changed on all 100 cases. Compare OGBench only at the aggregate level. All six policies within the corrected run share the same start and goal images for every case.

The accepted training seeds match the previous control pilot. All policies now stop Push-T training trajectories at the first hit of the recorded frame-25 goal. This removes 208 windows, leaving 1,992. Each demonstration ends with the observed successful image. Dreamer receives a bonus of one on success. Every step also earns `1 / (1 + position_error / 0.02 + angle_error / (π / 9))`. Position error includes the pusher and block in meters. Episode records still report the simulator reward. The other four tasks retain their data and rewards.

- **LeWAM** uses the ResNet spatial encoder, BatchNorm projector, ImageNet normalization and sampled future goals. Two history images are four actions apart. It predicts eight actions and the next strided image, masks unavailable history and tail actions, and executes four actions per plan. The initial goal countdown uses the median training length in whole chunks, capped at ten. Training uses a learning rate of 0.00015. The feature check rejects mean per-coordinate standard deviation at or below 0.001. The five runs measured 0.74 to 1.00 on sampled training images.
- **RoboJEPA** uses two-step rollouts from randomly chosen valid prefixes. The second prediction contributes the autoregressive loss, with feedback detached. The frozen DINOv2 encoder, small predictor and CEM budget are unchanged.
- **DreamerV3** keeps the offline actor and critic settings below. Only Push-T changes its training targets.

## Separate evaluation protocols

**Released LeWAM on Push-T** reached 85 of 100 goals. [Episode records](released.csv) use one sampled window from each of the first 100 episodes of the [authors’ dataset](https://huggingface.co/datasets/LeWAM/lewam-pusht). These episodes share an initial pose. The median block displacement in these windows was 4.3 pixels, compared with 100 pixels for the pilot. The release check uses the [published weights](https://huggingface.co/LeWAM/lewam-pusht), 224 × 224 images, Pymunk, a 25-step goal offset and a 50-action limit. It executes five actions at a time without planner refinement. The seeds in this table control policy sampling and simulator reset. The dataset index identifies the actual start.

**Online DreamerV3 on Reacher** trained from scratch on 100 episodes of 100 actions without demonstrations or goal images. It samples latent states and actions, uses the score-function actor loss and trains on four 64-transition replay sequences per update. The ten updates after each episode total 1,000. Time limits preserve bootstrapping. [Evaluation](online.csv) uses the same first-positive-reward metric and 100 held-out cases as offline Reacher. It reached the target in 41 cases.

## Previous model-specific control

Successes per 100 held-out starts. BC denotes behavior cloning.

| Task | LeWAM | RoboJEPA | DreamerV3 | BC | Nearest | Zero |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Reacher Easy | 25 | 19 | 54 | 62 | 67 | 0 |
| Push-T | 0 | 1 | 0 | 1 | 0 | 0 |
| PushCube | 6 | 1 | 0 | 94 | 80 | 0 |
| PickCube | 0 | 0 | 0 | 0 | 0 | 0 |
| OGBench Cube | 0 | 0 | 0 | 36 | 42 | 0 |

The previous control policies generally scored lower than retrieval. On PushCube, LeWAM gained six successes and lost one compared with its original planner. DreamerV3 lost all 31 previous successes. These runs changed action selection and training for DreamerV3, so the differences do not isolate the effect of the numerical fix.

The initial and goal image hashes matched the original run for all 400 cases outside OGBench. For OGBench the seeds, task IDs and reference lengths matched, but the RGB hashes differed on all 100 cases. Compare its two runs only at the aggregate level. All six policies within each run shared identical case hashes.

The previous control run used the same training seeds, minibatch sampler, goal generation and action limits as the retrieval pilot. The accepted training seeds and window counts matched on every task. All three models choose actions independently of the retrieval pool. The three baselines run again on the same cases. [Control episode records](control.csv) use the same columns as the [original records](episodes.csv).

- **LeWAM** encodes the current and goal frames, samples four actions from its learned flow with eight integration steps and executes the chunk. It resamples after four actions unless the episode has ended.
- **RoboJEPA** uses the frozen DINOv2 encoder from the first run. It plans with up to three consecutive observations and the actions between them. Three CEM iterations each sample 32 two-action plans and keep six elites. It executes one action before replanning. The maximum context and planning horizon together fit the four-transition training window.
- **DreamerV3** learns a goal-conditioned actor and critic offline. The model sees the RGB observation and fixed RGB goal as six channels. It learns rewards from the simulator and marks the final transition of each reference trajectory as terminal. Push-T keeps the complete 25-action exploration trajectory and uses its native block-distance reward with control cost. Imagined rollouts train the actor and critic. Each real observation and preceding action update the recurrent state, then the actor supplies its mean action.

Each episode resets policy memory. LeWAM and CEM use an independent generator seeded with the case seed. The models have the same interaction limits and update count, with different inference costs. DreamerV3 uses reward supervision and Adam with model, actor and critic learning rates of 0.0001, 0.00003 and 0.00003, separate gradient clipping and a slow critic. It gets no additional online training.

## Original retrieval results

Successes per 100 held-out starts in the first Modal run.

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

## Retrieval protocol

For each task, collect 100 training trajectories and 100 held-out cases. Training seeds start at 0 and evaluation seeds at 10,000. Each slot retries in increments of 100 within its own split. The generator skips initially solved Reacher starts, Push-T trajectories with less than 2 cm of block displacement, failed reference rollouts and training trajectories shorter than four actions. This conditions the evaluation on reference-solvable goals. It does not remove cases based on any evaluated policy’s behavior.

Reacher needed eight replacements in training and four in evaluation. Push-T needed three in evaluation. All other slots used the first seed. Training produced 1,543 Reacher, 2,200 Push-T, 1,094 PushCube, 2,187 PickCube and 4,299 OGBench windows.

Within each run all policies share a recorded initial observation. Push-T regenerates the seeded pose and checks the state for equality, allowing at most one level of 8-bit RGB variation in a fresh render. OGBench settles the goal with random actions that can change the arm controls even under a fixed reset seed. The runner checks the initial pose and target, then restores the recorded MuJoCo data before each policy acts. Subsequent observations come directly from the simulator. In a separate check, 8 of 10 PushCube reference starts showed some state variation between two identical action replays. All 20 replays succeeded. Matching reset images does not guarantee identical contact dynamics.

All learned methods see the same 64 × 64 RGB observations and 1,000 minibatches of 32 four-transition windows drawn with seed 0. Each uses AdamW with learning rate 0.0005, weight decay 0.001 and gradient norm clipping at 1. The training sampler includes the final transition and never crosses resets. Each policy executes up to four actions before replanning. The scorer checks success after every action and stops at the first hit or time limit.

- **Zero** always outputs zero control. **BC** trains a convolutional network to regress action chunks from current and goal images.
- **Nearest** averages each 4 × 4 pixel cell and ranks all training windows by squared image distance on the current and goal views together. It executes the closest window.
- **LeWAM, RoboJEPA and DreamerV3** predict the result of the closest 32 windows and minimize their own final latent distance to the goal. For exactly equal costs the first candidate wins. The original DreamerV3 run used straight-through arithmetic that could introduce roundoff in equal categorical states. The new implementation preserves exact one-hot values. Every model starts its prediction from the current image. No model gets additional online interactions.
- **LeWAM** trains its joint flow and prediction objectives. The comparison uses the dynamics branch to score the shared proposals. **RoboJEPA** resizes to 56 × 56 for a frozen pretrained DINOv2 ViT-S/14 patch encoder, a source of extra visual pretraining. **DreamerV3** trains its recurrent world model on the same trajectories and compares categorical latents. Its online actor-critic is outside this pilot.

[Episode records](episodes.csv) contain one row per paired case, with reset seed, OGBench task ID, the first 16 hex digits of the SHA-256 hashes of the initial and goal RGB tensors, reference length and each policy’s success flag, action count and summed reward up to stopping. Rewards have different meanings across tasks.

## Reproduce

Use Python 3.11 with the repository installed. Install the relevant simulator extra and torchvision. The first run downloads DINOv2 ViT-S/14 via Torch Hub. Run from the repository root with one of the environment IDs above.

```bash
python -m experiments.manipulation.run DMControl/reacher-easy --output reacher.csv
python -m experiments.manipulation.run DMControl/reacher-easy --control --output reacher-corrected.csv
python -m experiments.manipulation.online --device cuda --output online.csv
```

The current `--control` flag runs the corrected comparison. For the earlier control results, use revision `12f4cb1`. The released Push-T check additionally requires stable-worldmodel 0.1.1, h5py, the [uncompressed dataset](https://github.com/MinghaoFu/lewam/blob/85f014f2c7b503dedd2cb2cd195ce573b1c7737a/docs/DATA.md), a local checkpoint folder containing `lewam_best.pt` and `lewam_config.json`, and a trusted checkout of [LeWAM](https://github.com/MinghaoFu/lewam/tree/85f014f2c7b503dedd2cb2cd195ce573b1c7737a). The reference loader executes selected definitions from that checkout.

```bash
python -m experiments.manipulation.released --data pusht.h5 --checkpoint lewam-pusht --reference lewam --output released.csv
```

A small end-to-end check uses `--demos 5 --starts 5 --updates 1`. ManiSkill uses CPU physics and requires a working Vulkan renderer. Use `--device cuda` for training on a GPU. The control runs used Modal T4 GPUs, OSMesa for Reacher, EGL for Push-T and OGBench, and Vulkan for ManiSkill. The original Reacher run trained on CPU.

The runs used PyTorch 2.8.0, torchvision 0.23.0, MuJoCo 4.1.0, dm_control 1.0.53, mani_skill 3.0.1 and ogbench 1.2.2. The DINOv2 checkpoint SHA-256 was `b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9`. Rendering and upstream OGBench goal settling can vary across runs. Pairing is checked within a run.
