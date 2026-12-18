# LIBERO from demonstrations

This experiment trains a separate policy per task and evaluates all five policies from the same three saved starts. Each row of [results.csv](results.csv) gives the step limit, reset seeds, training demonstration indices and count of successful starts per model. The benchmark counts a start once if LIBERO reports success during an active step, including the last allowed step.

## First success, gripper timing and camera calibration

[timing.csv](timing.csv) compares fresh controls with the changes below on the same ten tasks, 32 demonstrations per task and 30 starts as [multiseed.csv](multiseed.csv). Each row records the reset and settled hashes, demonstration IDs, outcomes and episode lengths. This run uses training seed 0, 2,000 updates per task and PyTorch 2.8 on Modal CPUs with two Torch threads. A single success moves the rate by 3.3 percentage points.

- **DreamerV3** checks LIBERO’s task predicate on the saved simulator states and stops the demonstration at first success. The last retained action gets reward 1 and ends the episode. This applies to offline training and demonstration replay during online training. All 320 demonstrations reached success before the recorded label, by a median of 11 actions. The control trains separately on the original labels.
- **RoboJEPA** scores the selected demonstration plan with the original gripper sequence and shifts of one or two actions in either direction. It holds the endpoint commands when shifting. CEM then refines the arm while keeping the winning gripper commands fixed. The control keeps the original timing.
- **LeWAM** selects a goal by matching pooled agent images at 32 × 32. It divides absolute pixel differences by the training starts’ pixel standard deviation plus 0.03 and adds a small joint-distance penalty. Both cameras still condition action prediction. The control uses the previous two-camera cosine similarity.
- **Camera calibration** compares each live camera’s mean brightness at reset with that camera’s training starts. A ratio more than 10% from one sets an episode-wide gain bounded to [0.5, 1.5]. This changes only the policy input.

The `control` columns use the previous behavior at `d56c527`. The `policy` columns apply the model-specific change alone. The `combined` columns also apply camera calibration. LeWAM and RoboJEPA reuse the same trained weights across variants. Both online DreamerV3 runs add 150 updates using three separate training starts. The online comparison does not isolate calibration from reward timing.

| Policy | Fresh control | Policy change alone | With calibration | Gained / lost vs control |
| --- | ---: | ---: | ---: | ---: |
| LeWAM | 14/30 | 14/30 | 14/30 | 0 / 0 |
| RoboJEPA | 11/30 | 9/30 | 9/30 | 0 / 2 |
| DreamerV3 | 8/30 | 6/30 | 6/30 | 2 / 4 |
| DreamerV3 after online training | 6/30 | — | 9/30 | 5 / 2 |

Camera calibration changed no offline success flags. Only online DreamerV3 gained successes overall. RoboJEPA’s fresh control solved two fewer starts than training seed 0 in the earlier run, so compare variants within this run. Gripper search is opt-in because it lost two starts with the same weights. The combination of fixed gripper timing and calibration was not measured separately.

To run the combined variants, use `--demos 32 --training-seeds 0 --updates 2000`. Add `--gripper-search` for RoboJEPA and `--online-updates-per-episode 50` for the online DreamerV3 comparison.

## Three training seeds and 32 demonstrations

This run uses the same ten tasks and 30 starts as the training budget pilot. Each task keeps its original 16 demonstrations and adds the next 16 eligible recordings under the same exclusion rule. [multiseed.csv](multiseed.csv) lists the indices, start hashes, successes and episode lengths. The suffix on each model column identifies the training seed. The `seed` field identifies the evaluation reset.

The three training seeds each use 2,000 updates per task, the best budget in the earlier pilot. The run uses PyTorch 2.8 on Modal CPUs with two Torch threads. The 90 evaluations per policy cover 30 distinct starts. Deterministic nearest-neighbor retrieval uses the same expanded training data and runs once per start.

| Policy | Seed 0 | Seed 1 | Seed 2 | Total | Success rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| LeWAM | 14/30 | 9/30 | 12/30 | 35/90 | 38.9% |
| RoboJEPA | 13/30 | 14/30 | 9/30 | 36/90 | 40.0% |
| DreamerV3 | 8/30 | 5/30 | 9/30 | 22/90 | 24.4% |
| DreamerV3 after online training | 6/30 | 6/30 | 8/30 | 20/90 | 22.2% |

Nearest-neighbor retrieval solved 17/30 starts (56.7%). RoboJEPA and LeWAM were one success apart across seeds. None of the learned policies solved either of the two LIBERO-10 tasks. Online fine-tuning retained nine DreamerV3 successes, lost 13 and gained 11. The earlier pilot used a different training budget for online fine-tuning, fewer demos and a single seed, so this comparison cannot isolate the effect of replay.

- **LeWAM** combines agent and wrist RGB in six channels for both history and goals. To select a terminal goal, it subtracts the average training scene from pooled, centered initial views and scores cosine similarity minus 0.1 times the mean absolute difference in standardized joint positions.
- **RoboJEPA** learns to predict the change in nine standardized joint positions from the current pose and a four-action chunk. The training objective adds a smooth L1 loss on these changes. During ranking and CEM, each candidate generates its own pose sequence from the live robot state. CEM fixes the gripper and limits arm corrections to ±0.08 before scoring.
- **DreamerV3** also runs an online evaluation after 50 updates on each of three separate training starts. Each minibatch contains 16 demonstration windows and 16 online windows. Both contribute to world model and actor-critic training. Only demonstrations supply imitation targets. The offline and online evaluations share the same starts.

## Training budget pilot

The earlier pilot at commit `34cedb3` covers tasks 0 and 1 in each suite, with the same three starts per task, 16 demonstrations and batch size of 32. Each row of the comparison uses checkpoints from a single training run per task on Modal CPUs with PyTorch 2.8 and three Torch threads. Evaluation uses a separate random stream at each checkpoint. [pilot.csv](pilot.csv) records success and episode length for each run. The numeric suffix is the number of offline updates.

| Policy | Earlier 400 | Pilot 400 | Pilot 2,000 | Pilot 10,000 |
| --- | ---: | ---: | ---: | ---: |
| LeWAM | 6 (20.0%) | 10 (33.3%) | 12 (40.0%) | 9 (30.0%) |
| RoboJEPA | 13 (43.3%) | 7 (23.3%) | 11 (36.7%) | 10 (33.3%) |
| DreamerV3 | 3 (10.0%) | 5 (16.7%) | 9 (30.0%) | 8 (26.7%) |

Each cell counts successes out of 30. Online DreamerV3 solved 0 (0.0%) after 150 additional updates. The earlier behavior cloning and nearest-neighbor controls solved 8 (26.7%) and 19 (63.3%) on these same starts.

All three models achieved their highest pilot success rate at 2,000 updates. Compared with the earlier 400-update policies, LeWAM and DreamerV3 each solved six additional starts at 2,000 and retained every previous success. RoboJEPA gained six starts and lost eight. Online training lost all eight offline DreamerV3 successes at 10,000 updates.

A disconnected first run finished the 400 and 2,000 evaluations. Its `interrupted_` columns are retained separately in [pilot.csv](pilot.csv). The table uses only the complete run. The same reset hashes and training seed produced different outcomes across Modal workers. At 400 and 2,000 updates respectively, RoboJEPA changed on four and seven starts, DreamerV3 changed on one at each budget, and LeWAM matched on all starts. A single success moves the rate by 3.3 percentage points.

### Pilot changes

- **LeWAM** samples through the last real transition. Following the [reference dataset](https://github.com/MinghaoFu/lewam/blob/85f014f2c7b503dedd2cb2cd195ce573b1c7737a/lewam/train/datasets.py#L286-L303), it masks padding in both action and state prediction losses. The initial camera view selects the closest demonstration by cosine similarity of mean-centered, pooled images. Its terminal image and joint state remain the goal for that episode.
- **RoboJEPA** encodes 112 × 112 views with frozen DINOv2 ViT-S/14 and pools the 8 × 8 patch grid to 4 × 4. The top-ranked demonstration plan initializes [CEM](https://github.com/facebookresearch/robo_jepa/blob/f93106f5f4a451fd526d51778aa8ab7c852eb824/docs/planning.md#L23-L33). Each of three iterations uses 32 candidates and six elites, starting with a standard deviation of 0.04. The final plan keeps the recorded gripper commands and limits each arm correction to ±0.08.
- **DreamerV3** learns a convolutional encoder and decoder for 64 × 64 RGB alongside the joint state. It uses 15 imagined steps and a [replay value loss](https://github.com/danijar/dreamerv3/blob/e01491fad6434b2245a3b8ca201dd7faedcc458c/dreamerv3/agent.py#L218-L234) weighted by 0.3. Offline training retains the imitation and reward weighting below.
- **Online DreamerV3** starts from the 10,000-update checkpoint. It samples actions on three distinct saved training starts outside the evaluation set (seeds 0, 1 and 2, indices 42, 23 and 41). After each episode it makes 50 updates from the collected episodes using the model and actor-critic losses without imitation. Partial chunks retain executed actions and zero-fill unused controls. Time limits allow bootstrapping. Only the subsequent evaluation on the original starts contributes to `dreamerv3_online`.

These are small LIBERO adaptations. The pilot changes several components together and cannot attribute gains to individual changes or reproduce the papers’ scores.

## Full benchmark at 400 updates

The earlier Modal CPU run at commit `aad7518` covered 130 tasks and 390 starts per model. Each start has equal weight, so LIBERO-90 contributes 270 of the 390 starts.

| Suite | Starts | LeWAM | RoboJEPA | DreamerV3 | Behavior cloning | Nearest |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Spatial | 30 | 3 | 14 | 6 | 10 | 19 |
| Object | 30 | 3 | 17 | 0 | 0 | 20 |
| Goal | 30 | 13 | 18 | 8 | 15 | 26 |
| LIBERO-10 | 30 | 2 | 5 | 0 | 0 | 6 |
| LIBERO-90 | 270 | 86 | 133 | 47 | 74 | 151 |
| Total | 390 | 107 (27.4%) | 187 (47.9%) | 61 (15.6%) | 99 (25.4%) | 222 (56.9%) |

Nearest retrieval solved 222 starts. RoboJEPA solved 63 starts that nearest retrieval missed and missed 98 that nearest retrieval solved. Both policies used the same candidate set construction. Visual ranking reduced the overall count by 35.

## Paired records

[episodes.csv](episodes.csv) has one row per task and seed. `index` identifies the saved initial state. `start` and `settled` are the first 16 hex digits of SHA-256 over the state observation (`obs.numpy().tobytes()`) before and after the five zero actions used by [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/8f1084e3132a39270c3a13ebe37270a43ece2a01/libero/lifelong/metric.py#L117-L124). The new runs check both hashes and reject already-solved starts. Each model column records success as 0 or 1. Its `_steps` column counts policy actions through success or the step limit (`cap`), excluding settling.

The unprefixed columns give the full benchmark results. The earlier runs started directly from the saved state. They use the same seeds but different first policy observations.

| Prefix | Earlier configuration |
| --- | --- |
| `unsettled_` | Matched budgets before settling, history masking, relative joint rollouts and the DreamerV3 actor changes |
| `unbounded_dreamerv3` | Same earlier DreamerV3 setup with recurrent state carried throughout evaluation |
| `previous_` | LeWAM trained on 16 demos and the other two models on eight |
| `three_frame_robojepa` | RoboJEPA with the last frame of each training window omitted |
| `baseline_` | Eight demos with images paired with the action that produced them |

## Reproduce one task

Use a separate Python 3.11 environment with `pip install -e . hf-libero==0.1.6 h5py` from the repository root. Download the matching [HDF5 demonstration file](https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets) and run, for example,

```bash
python -m experiments.libero.run LIBERO/goal/0 lewam libero_goal/open_the_middle_drawer_of_the_cabinet_demo.hdf5
```

Choose `lewam`, `robojepa`, `dreamerv3`, `bc` or `nearest`. RoboJEPA downloads DINOv2 ViT-S/14 through Torch Hub. Use `--updates 1` for a smoke test. For the three-seed experiment, add `--demos 32 --training-seeds 0 1 2 --updates 2000`. The 32-demo selection covers tasks 0 and 1 in each suite. Multiple update budgets evaluate checkpoints from a single training trajectory per seed. Add `--online-updates-per-episode 50` to the DreamerV3 command to evaluate online fine-tuning after the last checkpoint. The default is 400 updates. The nearest-neighbor control needs no training. Each policy executes four actions before observing again. The simulator reports task success independently of training losses and predicted rewards.

## Full benchmark protocol

LIBERO records the camera and robot joints after an action. The original full benchmark kept all frames and discarded the first control, reward and done flag. Every sampled transition stays inside its demonstration. Demo 8 is reserved for diagnostics. The training list excludes demos whose initial state is closest in Euclidean distance to one of the evaluation starts among LIBERO's saved states. This is an approximate filter because the recording starts after the simulator settles.

All five policies use the same 16 demonstrations and the same nine joint and gripper positions, standardized using training data. LeWAM, RoboJEPA and both controls use three observations spaced four steps apart. The controls and retrieval planner repeat the first observation when history is missing. The three world models also receive 64 × 64 agent-view images. To simulate lighting variation, LeWAM and DreamerV3 multiply all images in a training window by the same random factor between 0.7 and 1.15, clipping to [0, 1]. Evaluation uses unmodified images.

- **Nearest** executes the first four actions of the training window with the closest normalized joint history. This isolates the retrieval step of the RoboJEPA planner.
- **Behavior cloning** predicts four actions from the three robot states using two hidden layers of 128 units and mean squared error. It uses no images.
- **LeWAM** masks missing history during [training](https://github.com/MinghaoFu/lewam/blob/85f014f2c7b503dedd2cb2cd195ce573b1c7737a/lewam/train/datasets.py#L277-L284) and [action sampling](https://github.com/MinghaoFu/lewam/blob/85f014f2c7b503dedd2cb2cd195ce573b1c7737a/lewam/eval/policy.py#L158-L167). It trains toward each demo's final image and robot state and uses the first training demo's goal at evaluation.
- **RoboJEPA** uses frozen DINOv2 patch features and robot states. Training alternates randomly between original images and a cached version at 70% brightness. Each window contains four frames spaced four actions apart. Both teacher-forced and autoregressive losses cover all three transitions.
- **DreamerV3** uses REINFORCE and continuation probabilities from the [revised actor loss](https://github.com/danijar/dreamerv3/blob/e01491fad6434b2245a3b8ca201dd7faedcc458c/dreamerv3/agent.py#L402-L421). It reconstructs an 8 × 8 pooled RGB view with the frame mean removed, together with the nine standardized positions. Half of each batch ends at the final transition. Each four-action chunk sums rewards and checks termination separately. The objective adds five times the reward loss and 30 times the actor's action mean squared error to the standard loss. Imitation gradients also train the observation encoder and recurrent model. At evaluation, it reconstructs the posterior from up to three recent observations and the two intervening action chunks, matching the longest context used for imitation. The reward and value heads use 51 bins over [−1, 1] in symlog space for this single-reward task.

### RoboJEPA planning

The [authors’ planner](https://github.com/facebookresearch/robo_jepa/blob/f93106f5f4a451fd526d51778aa8ab7c852eb824/docs/planning.md#L20-L33) uses CEM. This offline adaptation ranks demonstration windows instead. The closest initial image selects a reference demonstration. At each replan the policy matches the current view against the next 17 reference frames including the current position. Its target is 16 steps ahead of the match, capped at the last frame. The reference never moves backward.

The planner takes the 32 training windows closest to the current joint history by mean absolute difference. Each supplies 16 recorded actions in four chunks. The first chunk is always complete. Near a demo boundary, the remaining lookahead repeats the final action and state. Following the [reference state update](https://github.com/facebookresearch/robo_jepa/blob/f93106f5f4a451fd526d51778aa8ab7c852eb824/app/robo_jepa/world_model.py#L143-L148), rollouts start from the live robot state. Here we add the recorded joint displacements because LIBERO controls are Cartesian and the policy observes joint positions. The planner minimizes predicted visual distance to the target plus 0.1 times the joint history distance, then executes the first four actions.

Three starts per task give a coarse estimate. Several training and planning choices changed together, so the paired comparison cannot isolate the effect of any one change.
