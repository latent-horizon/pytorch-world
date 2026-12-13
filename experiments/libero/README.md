# LIBERO from demonstrations

This experiment trains a separate policy per task and evaluates all three policies from the same three saved starts. Each row of [results.csv](results.csv) gives the step limit, reset seeds, training demonstration indices and count of successful starts per model. The benchmark counts a start once if LIBERO reports success during an active step, including the last allowed step.

## Results

The Modal CPU run covered 130 tasks and 390 starts per model. Each start has equal weight, so LIBERO-90 contributes 270 of the 390 starts.

| Suite | Starts | LeWAM | RoboJEPA | DreamerV3 |
| --- | ---: | ---: | ---: | ---: |
| Spatial | 30 | 9 | 0 | 0 |
| Object | 30 | 2 | 0 | 0 |
| Goal | 30 | 14 | 0 | 0 |
| LIBERO-10 | 30 | 0 | 0 | 0 |
| LIBERO-90 | 270 | 76 | 1 | 7 |
| Total | 390 | 101 (25.9%) | 1 (0.3%) | 7 (1.8%) |

## Paired records

[episodes.csv](episodes.csv) has one row per task and seed. `index` identifies the saved initial state and `start` is the first 16 hex digits of SHA-256 over the initial state observation (`obs.numpy().tobytes()`). Every run matched this hash before taking an action. Each model column records success as 0 or 1. Its `_steps` column counts actions through success or the step limit (`cap`).

The `baseline_` columns preserve the original eight-demo runs that paired each recorded image with the action that produced it. Those runs scored 4/390 for LeWAM and 0/390 for both other models. The `three_frame_robojepa` columns preserve the intermediate run with corrected alignment and waypoints, which scored 2/390. The unprefixed columns give the results in the table above.

## Reproduce one task

Use a separate Python 3.11 environment with `pip install -e . hf-libero==0.1.6 h5py` from the repository root. Download the matching [HDF5 demonstration file](https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets) and run, for example,

```bash
python -m experiments.libero.run LIBERO/goal/0 lewam libero_goal/open_the_middle_drawer_of_the_cabinet_demo.hdf5
```

The model names are `lewam`, `robojepa` and `dreamerv3`. RoboJEPA downloads DINOv2 ViT-S/14 through Torch Hub. Use `--updates 1` for a smoke test. The measured runs use 400 updates, batches of 32 and 64 × 64 agent-view images. Each policy executes four actions before observing again. The simulator reports task success independently of training losses and predicted rewards.

## Protocol

LIBERO records the camera and robot joints after an action. The loader keeps all frames and discards the first control, reward and done flag. Every sampled transition stays inside its demonstration. Demo 8 is reserved for diagnostics. The training list excludes demos whose initial state is closest in Euclidean distance to one of the evaluation starts among LIBERO's saved states. This is an approximate filter because the recording starts after the simulator settles.

- **LeWAM** uses all 16 listed demonstrations, normalized joint and gripper positions, and the current image plus two earlier images spaced four steps apart. At the beginning it repeats the first observation. It trains toward each demo's final image and robot state and uses the first training demo's goal at evaluation.
- **RoboJEPA** uses the first eight demonstrations and frozen DINOv2 patch features. Each training window contains four frames spaced four actions apart. A zero action chunk pads the last frame so all three transitions contribute to the teacher-forced loss. It selects the closest initial image, then tracks progress within that demonstration by matching the current view to the next 17 frames including the current position. CEM plans toward the image 16 steps ahead of the match, capped at the last frame. The reference never moves backward.
- **DreamerV3** uses the first eight demonstrations. Half of each training batch ends at the final transition. Each four-action chunk sums rewards and checks termination separately. The objective adds 20 times the reward loss and 10 times the mean squared error between the actor's mean action and the demonstrated action to the standard loss. The imitation term updates the actor using detached posterior states.

These are compact offline configurations with different inputs and training budgets. Three starts per task give a coarse estimate. The comparison measures these particular configurations and cannot isolate the effect of one change.
