# LIBERO from demonstrations

This experiment trains a separate policy per task and evaluates all four policies from the same three saved starts. Each row of [results.csv](results.csv) gives the step limit, reset seeds, training demonstration indices and count of successful starts per model. The benchmark counts a start once if LIBERO reports success during an active step, including the last allowed step.

## Results

The Modal CPU run covered 130 tasks and 390 starts per model. Each start has equal weight, so LIBERO-90 contributes 270 of the 390 starts.

| Suite | Starts | LeWAM | RoboJEPA | DreamerV3 | Behavior cloning |
| --- | ---: | ---: | ---: | ---: | ---: |
| Spatial | 30 | 3 | 12 | 1 | 12 |
| Object | 30 | 2 | 16 | 0 | 0 |
| Goal | 30 | 10 | 22 | 2 | 14 |
| LIBERO-10 | 30 | 1 | 1 | 0 | 0 |
| LIBERO-90 | 270 | 76 | 129 | 1 | 72 |
| Total | 390 | 92 (23.6%) | 180 (46.2%) | 4 (1.0%) | 98 (25.1%) |

RoboJEPA's score includes retrieval of demonstrated actions at evaluation. As a control, we used the first two tasks in each suite (IDs 0 and 1) and the same three starts per task. Executing the nearest joint-history match directly solved 18/30 starts. Ranking candidates with RoboJEPA also solved 18/30, gaining six successes and losing six. The control covers only those 30 starts.

DreamerV3 solved 4/390 starts with a three-observation context and 0/390 with unbounded history. On held-out demo 8, we averaged predicted rewards on the last chunk of each 12-action window. Across tasks, the mean was 0.792 for terminal windows and 0.032 for the other windows. Successful reward prediction alone did not yield reliable control.

## Paired records

[episodes.csv](episodes.csv) has one row per task and seed. `index` identifies the saved initial state and `start` is the first 16 hex digits of SHA-256 over the initial state observation (`obs.numpy().tobytes()`). Every run matched this hash before taking an action. Each model column records success as 0 or 1. Its `_steps` column counts actions through success or the step limit (`cap`).

The `baseline_` columns preserve the original eight-demo runs that paired each recorded image with the action that produced it. Those runs scored 4/390 for LeWAM and 0/390 for both other models. The `three_frame_robojepa` columns preserve the intermediate run with corrected alignment and waypoints, which scored 2/390. The `previous_` columns record the last run before matching demonstration budgets. LeWAM used 16 demonstrations and scored 101/390. RoboJEPA with four-frame training windows and DreamerV3 each used eight and scored 1/390 and 7/390 respectively. The `unbounded_dreamerv3` columns show the current DreamerV3 configuration with recurrent state carried throughout evaluation. The unprefixed columns give the current results, including the new behavior-cloning baseline (`bc`).

## Reproduce one task

Use a separate Python 3.11 environment with `pip install -e . hf-libero==0.1.6 h5py` from the repository root. Download the matching [HDF5 demonstration file](https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets) and run, for example,

```bash
python -m experiments.libero.run LIBERO/goal/0 lewam libero_goal/open_the_middle_drawer_of_the_cabinet_demo.hdf5
```

The model names are `lewam`, `robojepa`, `dreamerv3` and `bc`. RoboJEPA downloads DINOv2 ViT-S/14 through Torch Hub. Use `--updates 1` for a smoke test. The measured runs use 400 updates, batches of 32 and 16 demonstrations per task. Each policy executes four actions before observing again. The simulator reports task success independently of training losses and predicted rewards.

## Protocol

LIBERO records the camera and robot joints after an action. The loader keeps all frames and discards the first control, reward and done flag. Every sampled transition stays inside its demonstration. Demo 8 is reserved for diagnostics. The training list excludes demos whose initial state is closest in Euclidean distance to one of the evaluation starts among LIBERO's saved states. This is an approximate filter because the recording starts after the simulator settles.

All four policies use the same 16 demonstrations and the same nine joint and gripper positions, standardized using training data. LeWAM, RoboJEPA and the baseline use a history of three observations spaced four steps apart, repeating the first observation at the start. The three world models also receive 64 × 64 agent-view images. To simulate lighting variation, LeWAM and DreamerV3 multiply all images in a training window by the same random factor between 0.7 and 1.15, clipping to [0, 1]. Evaluation uses unmodified images.

- **Behavior cloning** predicts four actions from the three robot states using two hidden layers of 128 units and mean squared error. It uses no images.
- **LeWAM** trains toward each demo's final image and robot state and uses the first training demo's goal at evaluation.
- **RoboJEPA** uses frozen DINOv2 patch features and robot states. Training alternates randomly between original images and a cached version at 70% brightness. Each window contains four frames spaced four actions apart. A zero action chunk pads the last frame. Both teacher-forced and autoregressive losses cover all three transitions.
- **DreamerV3** reconstructs an 8 × 8 pooled RGB view with the frame mean removed, together with the nine standardized positions. Half of each batch ends at the final transition. Each four-action chunk sums rewards and checks termination separately. The objective adds five times the reward loss and 30 times the actor's action mean squared error to the standard loss. Imitation gradients also train the observation encoder and recurrent model. At evaluation, it reconstructs the posterior from up to three recent observations and the two intervening action chunks, matching the longest context used for imitation. The reward and value heads use 51 bins over [−1, 1] in symlog space for this single-reward task.

### RoboJEPA planning

The closest initial image selects a reference demonstration. At each replan the policy matches the current view against the next 17 reference frames including the current position. Its target is 16 steps ahead of the match, capped at the last frame. The reference never moves backward.

The planner takes the 32 training windows closest to the current joint history by mean absolute difference. Each supplies 16 recorded actions in four chunks. The first chunk is always complete. Near a demo boundary, the remaining lookahead repeats the final action and state. Rollouts start from the live robot state and use each candidate's recorded states for the remaining chunks. The planner minimizes predicted visual distance to the target plus 0.1 times the joint history distance, then executes the first four actions.

Three starts per task give a coarse estimate. Several training and planning choices changed together, so the paired comparison cannot isolate the effect of any one change.
