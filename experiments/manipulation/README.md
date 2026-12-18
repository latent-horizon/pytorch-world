# Visual planning on five control and manipulation tasks

## Three-model Push-T comparison (LeWAM, LeWM, RoboJEPA)

After fixing BatchNorm calibration, per-episode planner gradient clipping, single-step contact detection, LeWAM's 64 px encoder resolution (`compact=True`, 8×8 feature map), and RoboJEPA's 8×8 multi-block encoder pretraining, we re-evaluated **LeWAM**, **LeWM** and **RoboJEPA** from random initialization across three training seeds (`0, 1, 2`) on the same 500 extended 64 px trajectories (`B`) and paired start–goal cases.

Each model trains for **15,000 updates** with cosine learning-rate decay and 10% linear warmup (`batch_size=32`, `lr=5e-4`). RoboJEPA first pretrains its 8×8 V-JEPA 2.1 encoder for **5,000 updates** before freezing it. Unlike earlier runs, both `train` (100 cases) and `held_out` (100 cases) use matched **25-action goals**.

### Results across three seeds

The [4,200 rollouts](pusht_compare.csv) share all 100 held-out start–goal hashes and all 100 training start hashes with [pusht_ab.csv](pusht_ab.csv). Each cell reports the mean over 300 rollouts per split in **train / held-out** order.

| Controller | Success | Ranking (5-step) | Block error (mm) | Contact | Held-out by seed |
| --- | ---: | ---: | ---: | ---: | ---: |
| LeWAM direct | 12.0% / 23.0% | 89.0% / 87.4% | 76.0 / 77.9 | 100.0% / 100.0% | 25, 24, 20 |
| LeWAM best of 32 | 34.0% / 29.7% | 89.0% / 87.4% | 38.6 / 43.8 | 100.0% / 100.0% | 27, 30, 32 |
| LeWAM gradient | **35.7% / 34.0%** | 89.0% / 87.4% | **32.0 / 34.8** | 99.7% / 100.0% | 37, 29, 36 |
| LeWM CEM (300/30/30, open-loop 25) | 4.3% / 3.7% | **91.8% / 87.5%** | 90.1 / 90.5 | 72.7% / 63.3% | 4, 4, 3 |
| LeWM MPC (300/30/10, receding h=5) | 5.3% / 2.0% | **91.8% / 87.5%** | 93.8 / 93.5 | 52.0% / 45.0% | 2, 2, 2 |
| RoboJEPA CEM (h=2, 32/6/3) | 2.0% / 1.3% | 64.5% / 62.5% | 94.0 / 93.9 | 29.7% / 31.3% | 1, 1, 2 |
| RoboJEPA CEM (h=5, 64/12/4, path) | 2.3% / 1.0% | 64.5% / 62.5% | 91.1 / 91.8 | 39.0% / 33.0% | 0, 0, 3 |

### Held-out ridge pose probes (3-seed mean)

Linear ridge probes fit on the 100 training cases (sampled every 5 steps through action 25) and scored on the 100 held-out cases:

| Model | Pusher $R^2$ $(x, y)$ | Block $R^2$ $(x, y)$ | Block angle median error | Feature std |
| --- | ---: | ---: | ---: | ---: |
| LeWAM (compact 8×8) | **0.992 / 0.991** | **0.921 / 0.916** | **63.0°** | 0.877 |
| LeWM (8×8 CLS) | 0.979 / 0.984 | 0.849 / 0.846 | 71.9° | 0.935 |
| RoboJEPA (8×8 V-JEPA, 5k enc) | 0.607 / 0.563 | 0.879 / 0.868 | 67.7° | 0.690 |

### Findings and comparison with paper-scale reproductions

- **Fixes substantially improved LeWAM on every seed.** Against the pre-fix 15k baseline in C (identical 300 held-out rollouts), LeWAM gradient rose from **21.7% → 34.0%** (+12.3 pp; 68 gained, 31 lost, block error 55.0 → 34.8 mm), best-of-32 rose from **22.0% → 29.7%** (+7.7 pp; 54 gained, 31 lost), and direct rose from **14.7% → 23.0%** (+8.3 pp; 49 gained, 24 lost). Gradient refinement now beats best-of-32 (+4.3 pp, 9.0 mm lower block error).
- **Matched 25-action goals erase Experiment C's apparent generalization gap.** With both splits evaluated at action 25, LeWAM gradient achieves **35.7% train vs 34.0% held-out** (block error 32.0 vs 34.8 mm).
- **LeWM learns strong dynamics but pure CEM struggles at 500 random-poke demos.** LeWM matches LeWAM's 5-step ranking (**87.5% held-out**, **91.8% train**) and achieves 0.98 pusher / 0.85 block $R^2$, yet reaches only 3.7% with open-loop CEM without a learned policy prior. By contrast, [examples/action/lewm.ipynb](../../examples/action/lewm.ipynb) reaches **77% reached / 74% final** using the paper's 224 px ViT-tiny model trained for ~26 GPU-hours on **18,685 expert episodes**, and the released 224 px LeWAM checkpoint reaches **96.7%** below.
- **RoboJEPA representations improved markedly but frozen self-supervised features still fail to plan here.** Upgrading to 8×8 patches and multi-block masking raised pusher $R^2$ ~10× (from ~0.06 to 0.59) and block $R^2$ from 0.74 to 0.87, yet 5-step ranking stayed at 62.5% and held-out success at 1.0–1.3%.

All nine training runs, all held-out evaluations, and 280 of 300 training evaluations ran on `NVIDIA A100-PCIE-40GB` on Myriad; the resumed final 20 training cases of seed 0 ran on `Tesla V100-PCIE-32GB`.

### Reproduce

```bash
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
for seed in 0 1 2; do
    for model in lewm lewam robojepa; do
        python -m experiments.manipulation.pusht_compare data compare "$seed" --train "$model"
    done
    python -m experiments.manipulation.pusht_compare data compare "$seed" --evaluate
done
awk 'FNR == 1 && NR > 1 { next } 1' compare/rollouts-*.csv > pusht_compare.csv
```

## Push-T training budgets and planning horizons

**C** measures training duration using experiment B's 500 extended trajectories, balanced LeWAM goals and training seeds 0, 1 and 2. Each model starts from random weights once per seed. RoboJEPA keeps its encoder frozen after 2,000 pretraining updates. Each predictor or joint model trains continuously for 50,000 updates. Snapshots at 5,000, 15,000, 30,000 and 50,000 updates share the optimizer history. Batch normalization is recalibrated on a copy with the training random stream restored afterwards.

**E** varies RoboJEPA's CEM horizon at the 5,000-update snapshot. The two-action result comes from C. The other horizons are 5, 10 and 20 actions. Each controller replans after one action using up to three observations, 32 candidates, six elites, three iterations and the same terminal cost. Longer horizons use more prediction steps per decision. The five-action ranking probe remains fixed across horizons.

### Results across three seeds

The [11,400 rollouts](pusht_scaling.csv) use the same start and goal hashes as B. Each cell reports the mean over 100 training cases and 100 held-out cases per seed, in **train / held-out** order. The last column gives held-out successes out of 100 for seeds 0, 1 and 2. The 300 rollouts per setting and split reuse 100 distinct cases. Training goals use action 20 and held-out goals use action 25.

**C**  LeWAM best-of-32 reached 22.0% held-out success at both 15k and 30k updates. At 50k it solved 56.7% of training cases and 21.3% of held-out cases. Training longer than 15k mostly helped on familiar trajectories. The held-out ranking probe peaked at 15k, and contact was already near universal at 5k. The different goal horizons limit direct comparisons between the two splits.

| Controller | Updates | Success | Ranking | Block error (mm) | Contact | Held-out by seed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LeWAM direct | 5k | 14.7% / 8.3% | 86.1% / 84.9% | 88.1 / 90.8 | 100.0% / 99.7% | 7, 12, 6 |
| LeWAM direct | 15k | 26.3% / 14.7% | 86.8% / 85.8% | 63.5 / 79.0 | 99.7% / 100.0% | 9, 15, 20 |
| LeWAM direct | 30k | 33.7% / 15.7% | 85.6% / 83.7% | 57.0 / 84.9 | 99.7% / 100.0% | 18, 18, 11 |
| LeWAM direct | 50k | 40.7% / 15.3% | 86.6% / 82.7% | 51.1 / 83.1 | 100.0% / 100.0% | 15, 15, 16 |
| LeWAM best of 32 | 5k | 23.0% / 18.7% | 86.1% / 84.9% | 59.3 / 61.6 | 99.7% / 99.7% | 21, 16, 19 |
| LeWAM best of 32 | 15k | 39.7% / 22.0% | 86.8% / 85.8% | 39.9 / 58.6 | 99.7% / 100.0% | 19, 21, 26 |
| LeWAM best of 32 | 30k | 46.3% / 22.0% | 85.6% / 83.7% | 39.5 / 68.4 | 100.0% / 100.0% | 26, 21, 19 |
| LeWAM best of 32 | 50k | 56.7% / 21.3% | 86.6% / 82.7% | 35.4 / 66.0 | 100.0% / 100.0% | 26, 19, 19 |
| LeWAM gradient | 5k | 22.3% / 17.3% | 86.1% / 84.9% | 56.9 / 63.4 | 99.0% / 99.7% | 19, 16, 17 |
| LeWAM gradient | 15k | 40.7% / 21.7% | 86.8% / 85.8% | 40.5 / 55.0 | 98.7% / 99.3% | 18, 23, 24 |
| LeWAM gradient | 30k | 38.3% / 18.3% | 85.6% / 83.7% | 41.3 / 65.9 | 100.0% / 100.0% | 21, 20, 14 |
| LeWAM gradient | 50k | 52.7% / 21.3% | 86.6% / 82.7% | 34.1 / 61.1 | 100.0% / 100.0% | 23, 20, 21 |
| RoboJEPA CEM | 5k | 3.7% / 0.7% | 61.3% / 64.3% | 82.4 / 95.2 | 41.3% / 36.7% | 0, 2, 0 |
| RoboJEPA CEM | 15k | 4.0% / 1.0% | 64.7% / 65.1% | 80.6 / 93.8 | 38.3% / 32.7% | 1, 2, 0 |
| RoboJEPA CEM | 30k | 3.7% / 1.7% | 68.4% / 64.0% | 83.7 / 95.5 | 34.3% / 28.7% | 2, 1, 2 |
| RoboJEPA CEM | 50k | 3.7% / 1.7% | 72.1% / 65.3% | 85.5 / 93.5 | 31.7% / 31.0% | 2, 2, 1 |

**E**  A five-action plan solved nine held-out rollouts compared with two for a two-action plan. It gained eight successes and lost one on paired cases. The low counts make the size of the improvement uncertain. The ten- and twenty-action horizons solved one rollout each. Even the best horizon made contact in only 34% of held-out rollouts.

| CEM horizon | Success | Ranking | Block error (mm) | Contact | Held-out by seed |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 3.7% / 0.7% | 61.3% / 64.3% | 82.4 / 95.2 | 41.3% / 36.7% | 0, 2, 0 |
| 5 | 1.3% / 3.0% | 61.3% / 64.3% | 81.7 / 92.8 | 43.3% / 34.0% | 4, 4, 1 |
| 10 | 2.3% / 0.3% | 61.3% / 64.3% | 80.8 / 94.5 | 43.0% / 32.0% | 1, 0, 0 |
| 20 | 0.0% / 0.3% | 61.3% / 64.3% | 81.6 / 93.1 | 45.0% / 34.3% | 0, 1, 0 |

Myriad ran all six training jobs on A100s and evaluated snapshots on A100s and V100s. Fresh training with the same seeds did not reproduce B exactly. At 5k updates the success flag differed on 314 of 1,800 LeWAM rollouts and 2 of 600 RoboJEPA rollouts across both splits. The cause of the variation is unresolved. All comparisons here use C's own 5k baseline. Saved snapshots contain model weights and buffers for evaluation.

### Reproduce

Reuse the trajectory directory from the paired experiments below. Every setting uses the same 100 training and 100 held-out cases, with the same scoring and evaluation batches.

```bash
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
for seed in 0 1 2; do
    for model in robojepa lewam; do
        python -m experiments.manipulation.pusht_scaling data scaling "$seed" --train "$model"
    done
    for updates in 5000 15000 30000 50000; do
        python -m experiments.manipulation.pusht_scaling data scaling "$seed" --updates "$updates"
    done
    for horizon in 5 10 20; do
        python -m experiments.manipulation.pusht_scaling data scaling "$seed" --updates 5000 --horizon "$horizon"
    done
done
awk 'FNR == 1 && NR > 1 { next } 1' scaling/rollouts-*.csv > pusht_scaling.csv
```

## Paired Push-T training experiments

The [rollout records](pusht_ab.csv) cover three training seeds (0, 1, 2). Each run starts from random weights and uses 500 demonstrations, 2,000 V-JEPA 2.1 encoder updates for RoboJEPA and 5,000 updates per model. The controllers and batch size follow the original pilot below. Both arms reject resets with initial contacts. A and B share the same trajectories up to A's cutoff.

- **A** ends each demonstration at the first hit of its 25-action goal. LeWAM clips a uniformly sampled horizon to the available future. This gives 11,260 actions and 9,260 five-action windows.
- **B** continues those demonstrations through action 50, giving 25,000 actions and 23,000 windows. Each LeWAM batch contains three or four examples of each horizon (5, 10, …, 50 actions). For each example, LeWAM samples a valid start uniformly. RoboJEPA uses the longer trajectories without goal conditioning.

### Results

Each row averages 100 cases per seed. The same cases recur across seeds, models and arms. Success counts in parentheses follow training seeds 0, 1 and 2 in order.

| Split | Arm | Controller | Success (per seed) | Ranking | Block error (mm) | First contact |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Held out | A | LeWAM direct | 11.3% (13, 11, 10) | 86.0% | 86.3 | 92.0% |
| Held out | B | LeWAM direct | 7.3% (8, 8, 6) | 85.8% | 95.5 | 99.7% |
| Held out | A | LeWAM best of 32 | 9.7% (11, 7, 11) | 86.0% | 84.1 | 89.7% |
| Held out | B | LeWAM best of 32 | 18.0% (21, 19, 14) | 85.8% | 61.9 | 100.0% |
| Held out | A | LeWAM gradient | 8.0% (7, 9, 8) | 86.0% | 84.1 | 91.3% |
| Held out | B | LeWAM gradient | 19.3% (19, 18, 21) | 85.8% | 62.3 | 99.3% |
| Held out | A | RoboJEPA CEM | 0.3% (1, 0, 0) | 62.6% | 97.3 | 29.3% |
| Held out | B | RoboJEPA CEM | 0.7% (0, 2, 0) | 64.4% | 95.5 | 36.0% |
| Train | A | LeWAM direct | 15.3% (15, 14, 17) | 87.0% | 77.3 | 97.7% |
| Train | B | LeWAM direct | 11.7% (10, 13, 12) | 86.1% | 97.2 | 100.0% |
| Train | A | LeWAM best of 32 | 10.3% (11, 13, 7) | 87.0% | 76.3 | 97.3% |
| Train | B | LeWAM best of 32 | 23.3% (27, 23, 20) | 86.1% | 60.5 | 100.0% |
| Train | A | LeWAM gradient | 10.3% (10, 12, 9) | 87.0% | 77.0 | 97.0% |
| Train | B | LeWAM gradient | 21.3% (26, 20, 18) | 86.1% | 57.4 | 98.7% |
| Train | A | RoboJEPA CEM | 1.7% (3, 0, 2) | 62.0% | 83.2 | 37.0% |
| Train | B | RoboJEPA CEM | 3.7% (5, 4, 2) | 61.9% | 82.7 | 39.3% |

Both LeWAM planners improved held-out success and reduced block error on every seed. On paired case and seed combinations, gradient planning solved 52 new cases and lost 18, for a net gain of 34 out of 300. Best-of-32 gained 41 and lost 16. Direct control lost 12 net successes despite making contact more often. Five-action ranking accuracy barely changed, so this probe alone does not explain the planning gains. B changes both demonstration length and LeWAM horizon sampling, so the experiment cannot separate their effects.

RoboJEPA reached the block in only 36% of held-out B rollouts and solved two, up from one in A. These counts provide little evidence of a meaningful improvement. Its low training success suggests difficulties even on familiar trajectories.

### Protocol

Each controller has 50 actions to reach the target. A hit requires the joint Euclidean error across the pusher and block positions to be under 20 mm and the block angle error to be under 20°. Block error is the distance from the block center to its goal at first hit or timeout. Contact counts any pusher–block contact at a physics substep through that endpoint. A zero contact step means no contact.

The held-out split uses 100 fixed goals at action 25. Only 84 training demonstrations in A include action 25, so training scores use the first 100 demonstrations that include action 20 with at least 20 mm of block displacement at that point. Both arms use those same action-20 goals. The split scores measure different horizons. Initial mean block error is 95.8 mm on training cases and 105.1 mm on held-out cases.

For each case, replay the demonstration to five actions before its goal. Rank 16 continuations consisting of the recorded actions, 13 noisy variants, zero actions and reversed action signs. The simulator cost is the maximum of normalized position error and normalized angle error, using the success thresholds as denominators. Expert replay reproduced all 200 target poses exactly. LeWAM predicts one five-action stride with squared latent error. RoboJEPA predicts five steps with absolute latent error. Agreement averages the fraction of correctly ordered non-tied pairs per case. This diagnostic uses recorded histories and a common five-action horizon. The three LeWAM rows share one ranking per case.

All A jobs finished before B started on Myriad. The runs used PyTorch 2.8.0, MuJoCo 4.1.0 and OSMesa on A100s except for B seed 2, which ran on a V100. Each batch of ten evaluation cases shares a planner random stream seeded by the first case. The original single-case EGL pilot uses different rendering and sampling, so compare A and B directly.

```bash
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
python -c 'from pathlib import Path; from experiments.manipulation.pusht_ab import collect_shard; collect_shard(Path("data"), 0, 1)'
for arm in A B; do
    for seed in 0 1 2; do
        python -m experiments.manipulation.pusht_ab data "$arm" "$seed" "$arm$seed.csv"
    done
done
awk 'FNR == 1 && NR > 1 { next } 1' A[012].csv B[012].csv > pusht_ab.csv
```

## Original Push-T pilot from random initialization

The recorded MuJoCo results use the reset sampler from revision `54fdf1b`. Current random resets resample lanes where the T touches the pusher or a wall. Use that revision to reproduce the original starts and training trajectories.

LeWAM and RoboJEPA trained on the same 500 MuJoCo Push-T demonstrations with 64 × 64 RGB observations, seed 0 and batches of 32. All weights started from random initialization. Training trajectories end at the first hit of the goal recorded after 25 actions. Training seeds start at 0 and retry in increments of 500. Trajectories need at least five actions and 2 cm of block displacement.

- **RoboJEPA** first trained a four-layer V-JEPA 2.1 encoder on masked four-frame clips for 2,000 updates. It then froze the moving-average encoder and trained a four-layer action predictor for 5,000 updates with normalized patch predictions. CEM plans two actions ahead with 32 candidates, six elites and three iterations, replanning after each action.
- **LeWAM** trained its visual encoder, dynamics and action generator jointly for 5,000 updates. All three controllers share those weights. They use two observations spaced five actions apart and execute five actions per plan. Best-of-32 scores 32 sampled plans. Gradient planning also refines them for five Adam steps.

The [paired results](jepa.csv) record 100 held-out starts, with seeds beginning at 20,000 and retries in increments of 100. Every controller sees the same start and goal images for each seed. A hit by action 50 requires a combined pusher and block position error below 2 cm and a block angle error below 20°. These generated goals and the small training budget differ from the released LeWAM archive and RoboJEPA’s RoboCasa evaluation.

| Controller | Successes | Success rate |
| --- | ---: | ---: |
| LeWAM direct | 6/100 | 6% |
| LeWAM best of 32 | 12/100 | 12% |
| LeWAM gradient | 12/100 | 12% |
| RoboJEPA CEM | 2/100 | 2% |

Best-of-32 and gradient planning solved six cases in common and six each that the other missed. Gradient refinement added no net successes at this budget.

Run with PyTorch 2.8.0 and MuJoCo 4.1.0 on an L4 with EGL.

```bash
MUJOCO_GL=egl python -m experiments.manipulation.jepa PushT-v0 --device cuda --demos 500 --encoder-updates 2000 --updates 5000 --starts 100 --output jepa.csv
```

## Corrected control

The three five-task offline pilots use 100 demonstrations, one training seed and 100 held-out starts per task. Each model gets 1,000 updates. The release check and online DreamerV3 experiment use different data and appear separately.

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

## LeWAM goal-reaching suite

These runs evaluate the [released single-view checkpoints](https://github.com/MinghaoFu/lewam/blob/85f014f2c7b503dedd2cb2cd195ce573b1c7737a/docs/REPRODUCE.md#checkpoints) on sampled goals from each task’s training archive. Each controller uses the same 50 windows for each seed (42, 0 and 1). TwoRoom has 148 unique windows because two recur across draws. We retained the original draws. The seeds select windows and policy noise, and all three runs use the same weights for each task.

Success rates in `torch_world` over 150 starts per cell use the released scoring rules. The last column gives the [authors’ checkpoint results](https://github.com/MinghaoFu/lewam/blob/85f014f2c7b503dedd2cb2cd195ce573b1c7737a/docs/REPRODUCE.md#results-of-the-released-checkpoints) in the same controller order where available.

| Task | Reactive | Best of 32 | Gradient | Release guide (%) |
| --- | ---: | ---: | ---: | ---: |
| Push-T | 84.7% | 95.3% | 96.7% | 85.3 / 95.3 / 98.7 |
| Cube | 99.3% | 100.0% | 100.0% | 99.3 / 100.0 / 100.0 |
| Scene | 90.7% | 96.0% | 96.7% | 90.7 / 96.0 / 97.3 |
| Puzzle 3×3 | 77.3% | 76.7% | 79.3% | 76.7 / 76.7 / 78.7 |
| Reacher | 43.3% | 36.0% | 38.0% | — |
| PointMaze Large | 100.0% | 100.0% | 100.0% | — |
| TwoRoom | 99.3% | 100.0% | 100.0% | — |
| Drawer Cleanup | 68.0% | 62.0% | 60.0% | 64.0 / 64.0 / 60.0 |
| Transport | 72.7% | 75.3% | 68.7% | — |
| Tool Hang | 90.0% | 92.7% | 93.3% | — |

The [released Drawer check](https://github.com/MinghaoFu/lewam/blob/85f014f2c7b503dedd2cb2cd195ce573b1c7737a/lewam/envs/dexmimicgen_env.py#L30-L38) uses the first hand’s finger joints at `9:12` in place of the second hand’s position. A [separate evaluation](drawer_corrected.csv) on the same starts uses `19:22` for the second hand in both the current and goal observations. This gives **64.7%, 67.3% and 60.0%**. The corrected rule can change when an episode stops and which episodes are still active at the next planning step.

The [nine new tasks](lewam_suite.csv) use Modal L4 GPUs. Each row records the absolute dataset index, episode and step, RGB hashes, success and first-hit or timeout length for both implementations. The [Push-T records](pusht.csv) come from the earlier T4 evaluation. The two implementations share the authors’ simulator, transforms, history buffer and action execution. The local path uses the `torch_world` encoder, action flow, dynamics and planner. The reference path uses the released model and controllers. This comparison tests model and planner agreement under a shared scoring rule.

The implementations agreed on **4,044 of 4,050** new outcomes. Relative to the reference run, `torch_world` reached one fewer Scene goal with gradient planning, one more Puzzle goal with reactive control and one more goal each on Transport and Tool Hang with best-of-32. On Drawer the gradient planners each solved one case the other missed. Including Push-T gives **4,494 of 4,500** matching outcomes.

Action counts differed on 221 of the 4,050 new comparisons. TwoRoom gradient planning accounted for 143 of those differences. Both implementations reached all 150 goals, averaging 76.28 actions locally and 76.05 in the reference run. The median absolute difference was 12 actions. The cause of the divergence remains unresolved.

The goal offset and action budget are 25/50 for Push-T, Cube, Scene, Puzzle and Reacher, 100/150 for TwoRoom and 50/100 for the other tasks. Controllers replan every five actions. Both planners sample 32 candidates. Gradient planning refines all candidates for five Adam steps. The controller time input saturates at ten dynamics steps, even on TwoRoom’s 20-step rollout.

Reacher requires both joints to match a future pose within 0.05 radians. The target marker stays visible. This differs from the Reacher Easy reward used for DreamerV3. Cube, Scene and Puzzle also require the end effector to be within 4 cm of its goal. Drawer, Transport and Tool Hang measure short-horizon goal reaching. These percentages do not measure completion of entire demonstrations.

### Reacher diagnostics

These [paired runs](reacher/) use the same 150 starts, checkpoint and noise seeds as the suite. All 450 strict outcomes and first-hit times at the original five-action interval matched the earlier run. The first three score columns count pose hits out of 150 at each per-joint tolerance in radians. The last column counts runs with positive fingertip reward in a separate Reacher Easy evaluation.

| Controller | Actions before replanning | 0.05 | 0.10 | 0.20 | Easy hits |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reactive | 5 | 65 | 87 | 110 | 26 |
| Reactive | 1 | 53 | 79 | 115 | 20 |
| Best of 32 | 5 | 54 | 85 | 117 | 31 |
| Best of 32 | 1 | 66 | 89 | 122 | 22 |
| Gradient | 5 | 57 | 86 | 115 | 31 |
| Gradient | 1 | 59 | 88 | 116 | 23 |

The tolerance has a larger effect than the replanning interval. At 0.05 radians, replanning every action gained 26 starts and lost 14 for best-of-32, gained 21 and lost 19 for gradient planning, and gained 15 and lost 27 for reactive control. More frequent replanning also consumes more samples from each seed’s noise stream.

We also simulated all 32 initial proposals for every start. The model’s ability to rank plans by their final joint error declined with rollout length. For each start we computed the Spearman correlation across proposals between predicted latent cost and simulated joint error relative to the same goal. The table averages those correlations and counts hits at exactly the specified action.

| Action | Mean rank correlation | Lowest predicted cost hits | Any proposal hits |
| --- | ---: | ---: | ---: |
| 5 | 0.833 | 15/150 | 29/150 |
| 25 | 0.286 | 14/150 | 113/150 |

At action 25 the median joint error of the chosen proposal was 0.175 radians. Selecting by actual simulated error would give 0.036 radians. This gap shows how often scoring misses a good proposal. It does not isolate errors in the dynamics from errors in the visual distance metric. The controller replans during execution, so open-loop hits and episode successes measure different things.

Run the diagnostics with the same LeWAM checkout, checkpoint and decompressed archive used for the suite.

```bash
python -m experiments.manipulation.lewam_reacher --reference lewam --checkpoint lewam-reacher --data reacher.h5 --output reacher
```

Each `outcomes-<seed>.csv` pairs controllers that execute five actions or one action before replanning. Both retain five-action history spacing and a 50-action budget. The three hit columns give the first action when both joint errors fall below the indicated tolerance in radians, with zero for a miss. Replay checks both physics steps per action and verifies strict hits against the simulator. Only the shoulder angle wraps.

The separate Easy run retains the recorded start, marker position and goal image. It uses the native Easy target size and reports the total fingertip reward over 100 physics steps. A positive reward indicates at least one hit. The goal image can show a pose away from the marker, so this measures how often the same policy satisfies a different objective.

Each `candidates-<seed>.csv` compares 32 open-loop proposals from the initial observation. Compare predicted latent mean squared error with simulated maximum absolute joint error at actions 5 and 25. Rank the candidates within each start to measure how well the model chooses between alternatives. Closed-loop controllers can change the plan before action 25.

### Reacher planning horizons and joint prediction

Use `experiments.manipulation.lewam_reacher.planning_policy(weights, 25, seed)` for five-action gradient planning with latent distance on Reacher. It scores one imagined dynamics step and executes five controls. The goal is still the image 25 controls after the start. The `lewam_suite` command keeps the released planner configuration for comparisons with the authors’ implementation.

The horizon experiment caps the imagined rollout at 5, 10 or 25 actions. The goal image stays 25 actions ahead of the initial frame. All controllers replan every five actions, keep the original time-to-go input and draw the same amount of proposal noise per active start at each replan. The baseline scores predicted image features by mean squared error.

**Five-action gradient planning with latent distance reached 83 of 150 goals (55.3%).** Compared with the 25-action baseline, it gained 38 starts and lost 12. Successes rose from 20 to 29 for seed 42, 17 to 29 for seed 0 and 20 to 25 for seed 1. Both 25-action latent baselines reproduced the original outcomes and action counts. The table counts successes within 0.05 radians on both joints out of 150 starts per cell.

| Actions planned | Best of 32, latent | Best of 32, joint | Gradient, latent | Gradient, joint |
| ---: | ---: | ---: | ---: | ---: |
| 5 | 67 | 70 | 83 | 69 |
| 10 | 66 | 61 | 68 | 54 |
| 25 | 54 | 46 | 57 | 56 |

The [seed 42](reacher/planning-42.csv), [seed 0](reacher/planning-0.csv) and [seed 1](reacher/planning-1.csv) records share dataset indices with the original suite. We used these starts to select the planning horizon and a separate set of goals to check the result.

For the [saved initial proposals](reacher/), selecting the lowest `cost_5` instead of the lowest `cost_25` reduced `error_5` on 134 starts, increased it on 12 and selected the same proposal on four. The median maximum joint error after the first five actions fell from 0.499 to 0.230 radians. This measures progress at the first replan only.

The joint head learns to predict shoulder sine and cosine and the wrist angle from frozen LeWAM features. It uses 64 randomly selected frames from each of 512 training episodes and 32 validation episodes. The split excludes all evaluation episodes from head fitting and validation. The original LeWAM checkpoint used the training archive that supplies the evaluation windows.

The head uses a two-hidden-layer MLP with widths 512 and 256, trained with AdamW for 50 epochs at a learning rate of 0.0005 and batch size 256. During planning the head decodes both the imagined state and the recorded goal image. The score squares the larger absolute joint error, with shoulder wraparound. Only the simulator checks success against the true goal angles.

On the [2,048 validation frames](reacher/head.csv) the mean maximum joint error was 0.0078 radians. Both joints were within 0.05 radians on every frame. This checks decoding on recorded images. Accuracy on imagined features remains unknown. Joint scoring improved best-of-32 by three successes at five actions and scored lower in the other five comparisons.

```bash
python -m experiments.manipulation.lewam_reacher_head --reference lewam --checkpoint lewam-reacher --data reacher.h5 --output reacher
```

### Reacher confirmation on fresh starts

Five-action gradient planning reached **79 of 150 goals (52.7%)**, up 12 percentage points from 61 of 150 (40.7%) for the original 25-action horizon. The shorter planner solved 39 cases the baseline missed and missed 21 the baseline solved. Both replanned every five actions with a 50-action budget and a 0.05-radian tolerance for each joint.

| Seed | 25 actions | 5 actions |
| --- | ---: | ---: |
| 100 | 21/50 | 30/50 |
| 101 | 19/50 | 24/50 |
| 102 | 21/50 | 25/50 |

The [paired records](reacher/confirmation.csv) include start and goal image hashes, outcomes and action counts. The 150 distinct episodes exclude all 147 earlier evaluation episodes and all 544 joint-head training and validation episodes. These starts are independent of horizon selection. The released checkpoint was trained on the same archive.

```bash
python -m experiments.manipulation.lewam_reacher --confirm --reference lewam --checkpoint lewam-reacher --data reacher.h5 --output reacher
```

## LeWAM Push-T checkpoint reproduction

This evaluates the [released checkpoint](https://huggingface.co/LeWAM/lewam-pusht/tree/d8e7039c6e3d8eaec320ba0d0122a5e9c9ce23c2) in Pymunk. Each controller sees the same 50 windows per seed from the full [training archive](https://huggingface.co/datasets/LeWAM/lewam-pusht/tree/63346c94f4dbe62b4744261c6c99d63cbff3f6e6). The seeds control window selection and action noise. They share one set of trained weights. [Table 8](https://arxiv.org/html/2610.12818v1) reports direct and gradient control. The [release guide](https://github.com/MinghaoFu/lewam/blob/85f014f2c7b503dedd2cb2cd195ce573b1c7737a/docs/REPRODUCE.md#results-of-the-released-checkpoints) also reports best-of-32.

| Controller | Seed 42 | Seed 0 | Seed 1 | Total | Success | Published |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct | 39/50 | 45/50 | 43/50 | 127/150 | 84.7% | 85.3% |
| Best of 32 | 47/50 | 47/50 | 49/50 | 143/150 | 95.3% | 95.3% |
| Gradient | 49/50 | 48/50 | 48/50 | 145/150 | 96.7% | 98.7% |

On one Modal T4, the authors’ model, policy and planner evaluated through `stable_worldmodel.World` agreed with `torch_world` on **450 of 450 binary outcomes**. Both used the same recorded endpoints. Gradient planning solved 20 cases that direct control missed and lost two that direct control solved, a net gain of 12 percentage points. Both implementations finished three successes below the published gradient result. This check leaves that difference unexplained.

[Paired cases](pusht.csv) record the episode, absolute row, start and goal RGB hashes, first hit or timeout, and action count. We follow the [authors’ sampler](https://github.com/MinghaoFu/lewam/blob/85f014f2c7b503dedd2cb2cd195ce573b1c7737a/lewam/eval/episodes.py#L92-L109), including its exclusion of the last eligible row. The initial and goal images come from the recording, 25 actions apart. After each five-action block, surviving cases replan from the simulator image and the observation five actions earlier. Gradient planning refines all 32 proposals with five Adam steps.

Success requires a joint pusher and block position error below 20 pixels and a block angle error below 20 degrees within 50 actions. None of the 150 starts meets both thresholds. Median block displacement is 21.7 pixels. For the 13 goals with at least 100 pixels of block displacement, direct control solved 8 and gradient planning solved all 13. The 7% pilot trained a small model on 100 demonstrations in MuJoCo and tested held-out starts with a median displacement of 100 pixels. These runs change the weights, simulator and goal distribution together, so their difference cannot isolate a planner effect.

## Separate evaluation protocols

**Earlier LeWAM subset check on Push-T** reached 85 of 100 goals. [Episode records](released.csv) use one sampled window from each of the first 100 episodes of the [authors’ dataset](https://huggingface.co/datasets/LeWAM/lewam-pusht). These episodes share an initial pose. The median block displacement in these windows was 4.3 pixels, compared with 100 pixels for the pilot. The release check uses the [published weights](https://huggingface.co/LeWAM/lewam-pusht), 224 × 224 images, Pymunk, a 25-step goal offset and a 50-action limit. It executes five actions at a time without planner refinement. The seeds in this table control policy sampling and simulator reset. The dataset index identifies the actual start.

**Online DreamerV3 on Reacher** trained from scratch on 100 episodes of 100 actions without demonstrations or goal images. It samples latent states and actions, uses the score-function actor loss and trains on four 64-transition replay sequences per update. The ten updates after each episode total 1,000. Time limits preserve bootstrapping. [Evaluation](online.csv) uses the same first-positive-reward metric and 100 held-out cases as offline Reacher. It reached the target in 41 cases.

[DreamerV3 Table 12](https://arxiv.org/pdf/2301.04104#page=36) reports a Reacher Easy score of 951 from full episodes after one million interaction steps. The [visual control configuration](https://github.com/danijar/dreamerv3/blob/e01491fad6434b2245a3b8ca201dd7faedcc458c/dreamerv3/configs.yaml#L184-L187) uses a training ratio of 256. A first-hit rate after 10,000 interactions cannot be compared to that return.

**RoboJEPA** evaluates a pretrained visual encoder and predictor on four [custom RoboCasa365 tasks](https://github.com/facebookresearch/robo_jepa/blob/f93106f5f4a451fd526d51778aa8ab7c852eb824/docs/planning.md#L57-L100). Reach and ObjectReach use normalized cumulative reward. ObstacleReach and ObjectPush use final reward. The release notes flag differences from Table 14 in kitchens, distance ranges, gripper search and the ObstacleReach horizon. The five-task pilot supplies no matching scores.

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

For the three-seed evaluation, install hdf5plugin to read the decompressed HDF5 archive. The SHA-256 digest of `pusht.h5.zst` is `a075dcd49120844a1720cd3f650519f934a632b5c3e9a5a4e413ba8b020aaa43` and the digest of `lewam_best.pt` is `e649a703b224e4144fa068b73ae6ab3735cf60b81ed2ffe36898c1e26474d5fb`. The evaluation uses PyTorch 2.8.0, Gymnasium 1.2.3, Pymunk 7.2.0, pygame 2.6.1 and 224 × 224 observations. Use a single batch of 50 per draw to preserve the order of random samples. CPU and CUDA generators can produce different trajectories.

```bash
SDL_VIDEODRIVER=dummy python -m experiments.manipulation.pusht --data pusht.h5 --checkpoint lewam-pusht --reference lewam --device cuda --output pusht.csv
```

For the other nine tasks, use a trusted [LeWAM checkout](https://github.com/MinghaoFu/lewam/tree/85f014f2c7b503dedd2cb2cd195ce573b1c7737a) and its evaluation dependencies. The [source manifest](lewam_sources.csv) lists Hugging Face repository IDs, revisions, filenames and SHA-256 digests. Use the model repository for `lewam_config.json` and `lewam_best.pt`, and the dataset repository of the same name for the archive. Decompress any outer Zstandard layer before running. No full RGB expansion is needed.

```bash
python -m experiments.manipulation.lewam_suite cube --data cube.h5 --checkpoint lewam-cube --reference lewam --output cube.csv
python -m experiments.manipulation.lewam_suite drawer --data drawer.h5 --checkpoint lewam-drawer --reference lewam --output drawer.csv
python -m experiments.manipulation.lewam_suite drawer --corrected --data drawer.h5 --checkpoint lewam-drawer --reference lewam --output drawer_corrected.csv
```

Use the task column in the manifest for the other runs. The evaluation used PyTorch 2.8.0, stable-worldmodel 0.1.1, MuJoCo 3.8.1, dm_control 1.0.41, OGBench 1.2.1, robosuite 1.5.1, [robomimic](https://github.com/ARISE-Initiative/robomimic/tree/9ce0651) and [DexMimicGen](https://github.com/NVlabs/dexmimicgen/tree/940e8a1b3ad70eb1925ada6b364b197de6bb2af9). The Modal runs extracted the selected endpoint pairs and episode XML on CPU before GPU evaluation. They used the existing reference loader for the released ResNet definitions. The command above reads the endpoints from HDF5 and imports the model from the checkout. Long gradient rollouts can recompute intermediate activations to fit GPU memory.

A small end-to-end check uses `--demos 5 --starts 5 --updates 1`. ManiSkill uses CPU physics and requires a working Vulkan renderer. Use `--device cuda` for training on a GPU. The control runs used Modal T4 GPUs, OSMesa for Reacher, EGL for Push-T and OGBench, and Vulkan for ManiSkill. The original Reacher run trained on CPU.

The runs used PyTorch 2.8.0, torchvision 0.23.0, MuJoCo 4.1.0, dm_control 1.0.53, mani_skill 3.0.1 and ogbench 1.2.2. The DINOv2 checkpoint SHA-256 was `b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9`. Rendering and upstream OGBench goal settling can vary across runs. Pairing is checked within a run.
