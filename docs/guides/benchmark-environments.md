# Benchmark experiments

`torch_world` works with 368 environments: 53 built-in tasks, 13 from OGBench, 28 from OCBench, 52 from the DeepMind Control Suite, Meta-World, ManiSkill and MyoSuite, 130 from LIBERO, 50 from RoboCasa and 42 from RoboDojo. `torch_world.envs` registers the 53 built-in tasks: 48 original task implementations (12 planning puzzles in five families, 13 mini-golf holes, 18 MuJoCo scenes, two Newton control systems and three Isaac Lab tabletop tasks) and benchmark recipes for the five original environments. It also registers 13 [OGBench](#ogbench) tasks, 28 [OCBench](#ocbench) tasks, 52 tasks from four [external suites](#external-suites), 130 [LIBERO](#libero) tasks and 50 [RoboCasa](#robocasa) tasks, and serves policies to [RoboDojo](#robodojo). Every task runs through one experiment protocol: `run_experiment` trains a world model on random-action data and compares model-based planning with random actions. The [Environments](../environments/index.md) page lists every task by category; to add one, see [Bring your own environment](custom-environment.md).

Scene geometry, observations, reward and success logic live in this repository. Isaac Lab supplies the Franka asset and simulation primitives; no upstream task configurations or task wrappers are used.

## Discover and run

```python
from torch_world.envs import KeyDoor
from torch_world.benchmarks import run_experiment

world = KeyDoor(quality="high")
world.show_env()  # initial observation and GT; no training
result = run_experiment(world, output_dir="runs/benchmarks")
world.show_success()
world.close()
```

Every new benchmark task has a named class exported from `torch_world.envs`, including `Maze`, `Sokoban`, `PegInsertion`, `NewtonAcrobot`, and `FrankaCubeLift`. Configure the world once in its constructor. `world.show_env()` resets and previews its first batch lane alongside **GT**; `world.show_success()` resets it to display an animated, verified reference episode alongside GT. Both reuse the same instance and leave it open.

`run_experiment(world)` resets the world during data collection and evaluation and leaves it open afterward, including on errors. It records the constructor settings and versioned task ID. Call `world.close()` when finished, or use `with KeyDoor(quality="high") as world:` for automatic cleanup. Do not pass `env_kwargs` together with an instance; configure that instance in its constructor.

Classes, registry IDs and `EnvSpec` recipes remain supported for configuration files and benchmark sweeps. With `run_experiment(KeyDoor, env_kwargs={"quality": "high"})`, the runner creates and closes its own world. `get_spec(world)` and `get_spec(KeyDoor)` expose the same metadata.

Listing environments imports no optional simulator. Filter with `list_envs(category="manipulation")`, `backend=` or `tag=`; `CATEGORIES` lists the categories in display order. `make(id, **overrides)` applies constructor overrides to the registered defaults. All new environments support context managers and `close()`.

| Member | Contract |
|---|---|
| `reset(seed=..., generator=...)` | Return batched observations; provide a seed **or** generator, not both |
| `step(action)` | Finite actions `(B, action_dim)`, clipped to `[-1, 1]`; return observations |
| `render_target()` | GT success-condition observation at model resolution |
| `render_frame()` / `render_goal_frame()` | Independent presentation frame and GT; simulator cameras are available even with state observations |
| `render()` | Current observation; RGB only when a pixel observation is configured |
| `state` | Observation/state snapshot; **not** a universal physics checkpoint |
| `transition.reward` | Float tensor `(B,)`, task-defined rewards |
| `transition.terminated`, `.truncated`, `.done` | Boolean tensors `(B,)`; termination and time limits remain separate |
| `transition.success` | Boolean tensor `(B,)` or `None` when there is no success signal |
| `collect(T)` | `observations`, `next_observations`, `states`, `actions`, `rewards`, `terminated`, `truncated`, `valid`, all `(B,T,...)`; `pixels` aliases image observations |

Finished lanes are externally absorbing until reset. Their padding has `valid=False`, zero reward and zero collected actions. Every collected action has a corresponding next observation; the transition reaching a terminal state is valid. This differs from the legacy pixel worlds' frame-sequence collection convention. Filter or mask `valid` when training; never train across padding/reset boundaries.

MuJoCo success requires both position tolerance and low scored-coordinate velocities: 0.5 units/s by default, 0.05 units/s for the Robotiq placement tasks. Those tasks additionally check finger opening and tool clearance.

Puzzles, MuJoCo and Newton tasks support `reset(state)` and `render(state)` for state-goal evaluation. Isaac Lab observations cannot restore physics state; compare those with seeded resets and `evaluation.benchmark`, not `evaluation.goal_reaching`.

## Install a backend

```bash
pip install -e ".[benchmark,notebooks,test]"  # 18 original MuJoCo tasks, notebook tools
pip install -e ".[newton]"                   # Newton articulated control
pip install -e ".[dmcontrol,maniskill]"      # external suites that share the benchmark pin
pip install -e ".[metaworld]"                # Meta-World, in its own environment: MuJoCo 3.6 to 3.16
pip install -e ".[myosuite]"                 # MyoSuite, in its own environment: MuJoCo 3.7 or later
```

The benchmark extra pins MuJoCo 4.1.0, the version used to verify the stored reference actions; MuJoCo 4 needs Python 3.11, so on Python 3.10 the extra falls back to MuJoCo 3.6.0, where the stored references are not verified. LeWAM pins MuJoCo 3.15.0 for its separate matched study; install these two extras in separate virtual environments. The resolver declares them mutually exclusive, and likewise `myosuite` and `benchmark`: MyoSuite 3 builds its models with MuJoCo's spec API from 3.7. `metaworld` and `benchmark` are exclusive too: Meta-World 3 breaks from MuJoCo 3.17, whose weld constraints carry 12 parameters, and metaworld 3.1 pins MuJoCo 3.3, which lacks `mj_copyData`. Reference replay is version-sensitive (the three pushing references were re-recorded for 4.1.0), so do not combine their results across simulator versions. The `action` extra remains available for existing environments. The core package still depends only on torch.

Newton uses its real Featherstone articulated-body solver, with CPU as the portable default. Pass `physics_device="cuda:0"` to use Warp/CUDA. `device` separately selects the output tensor device. Its images are schematic views of the simulated links, not photorealistic camera images.

Isaac Lab is installed separately in its supported GPU environment. Our scenes target **Isaac Lab 3.x** and its Newton/MJWarp backend. Follow [Isaac Lab installation](https://isaac-sim.github.io/IsaacLab/develop/source/setup/installation/index.html).

```python
with make("FrankaObstacleReach-v0", batch_size=64, device="cuda:0") as env:
    observation = env.reset(seed=7)
```

The environment owns the runtime by default; use `launch=False` inside an existing runtime. `isaac_scenes.build_config` creates our table, barriers/objects, observations, actions and objectives from scratch. A custom `cfg` can extend these scenes. Default policy observations contain joint positions/velocities, task position and target error. Success is a task-position error below 4 cm. Terminal observations are captured before internal autoresets. The shipped Isaac notebooks use state vectors for training and real cameras for previews, filmstrips, and GIFs. Pass `observation="rgb"` to train from the built-in camera; no custom configuration or callbacks are needed. `camera="task"` frames the arm and tabletop, while `camera="overview"` shows a wider scene. Terminal state and camera snapshots are both captured before autoreset. Custom camera configurations still require compatible `success_fn` and `target_fn` callbacks.

MuJoCo shares its compiled model across lanes and executes substeps in native code. Newton builds all worlds into one solver. Isaac Lab uses GPU batches. Puzzle stepping and rendering are vectorized over lanes; remaining loops represent sequential updates, scene construction, or individual MuJoCo renderer calls.

## OGBench

[OGBench](https://github.com/seohongpark/ogbench) tasks run behind the same protocol through `OGBench`, which steps one upstream Gymnasium environment per batch lane. Install the extra, `pip install "torch-world[ogbench]"`, on Python 3.12 or earlier: OGBench needs dm_control, whose `labmaze` dependency has no wheels for later versions. Name a task by its OGBench dataset name; the dataset type (`play`, `noisy`, `navigate`, `stitch`, ...) only selects data, not the environment.

```python
from torch_world.benchmarks import run_experiment
from torch_world.envs import OGBench

with OGBench("visual-cube-single-play-v0", task_id=2, batch_size=8) as world:
    observation = world.reset(seed=7)    # (8, 3, 64, 64)
    world.goal                           # the goal observation of evaluation task 2
    result = run_experiment(world)
```

| | goal-conditioned names | `-singletask` names |
|---|---|---|
| task | `task_id`, one of OGBench's five evaluation tasks | fixed by the name, e.g. `scene-play-singletask-task2-v0` |
| `goal` | the goal observation, so `render(goal)` returns it | none |
| reward | 1 on success, else 0 | OGBench's, from `-num_subtasks` (or -1 in mazes) up to 0 |
| `run_experiment` | plans toward the encoded goal, scored by OGBench's `success` | plans a reward head, scored by returns and `success` |

Observations follow OGBench: state vectors `(B, D)`, or `visual-` images `(B, 3, 64, 64)` in `[0, 1]` (`size` renders them at another resolution). Actions are OGBench's continuous controls in `[-1, 1]`. Episodes end on success and at OGBench's time limit. `transition.success` is the simulator's own flag, so the five OGBench evaluation tasks score exactly as upstream. `render_frame()` renders the upstream camera at `render_size` for state tasks, and `render_goal_frame()` is OGBench's rendering of the goal.

`state` is the observation: OGBench defines goals and success inside the simulator, so states are neither restorable nor scored from tensors, and `reset(state)` is not supported. OGBench draws some randomness from NumPy's global generator; each lane keeps its own stream, so `reset(seed=...)` is reproducible and leaves the caller's generator untouched. The one exception is upstream: manipulation goals settle under two random actions from an unseeded action space, so the arm pose in the goal varies between resets while the object targets that define success do not.

One task per OGBench family and observation type is registered as `OGBench/<name>` (`list_envs(backend="ogbench")`, listed on the [Environments](../environments/index.md#ogbench) page), so `make("OGBench/cube-single-play-v0")` works like any registered task. OGBench names are not Python identifiers, so these tasks have no named classes; `OGBench(name)` builds them and any other OGBench task, which carries its own `OGBench/<name>` spec, so runs are saved and summarized the same way. Discrete-action powderworld tasks are not supported. Train offline from the OGBench datasets with [`load_ogbench`](../datasets/trajectories.md#ogbench-datasets); the [OGBench notebook](https://github.com/latent-horizon/pytorch-world/blob/main/examples/envs/ogbench.ipynb) trains a RoboJEPA baseline.

## OCBench

[OCBench](https://github.com/seohongpark/ocbench) provides 28 UR5e + Robotiq 2F-85 manipulation tasks across five families (`block`, `chamber`, `switch`, `hanoi` and `bowling`), each registered as `OCBench/<name>` (`list_envs(backend="ocbench")`, listed on the [Environments](../environments/index.md#ocbench) page). `OCBench(name)` also builds any OCBench variant, including `-lite-` (shorter horizons), `-cpu-` (CPU MuJoCo), and `visual-` names. Install the extra with `pip install "torch-world[ocbench]"` on Python 3.12 or earlier (OCBench depends on `dm_control`); install `ocbench[mjwarp]` in an environment without the `benchmark` MuJoCo pin to enable GPU-parallel MJWarp simulation.

```python
from torch_world.envs import OCBench, make

with make("OCBench/block-single-task1-v0", batch_size=8) as world:
    observation = world.reset(seed=7)

with OCBench("visual-block-lite-single-task1-v0", size=64, camera="front") as world:
    observation = world.reset(seed=7)    # (1, 3, 64, 64)
```

With `sim_backend="auto"` (the default), names without `-cpu-` run all lanes in one GPU-parallel MJWarp environment when CUDA and `mujoco_warp` are available, and fall back to one CPU MuJoCo environment per lane otherwise; pass `sim_backend="cpu"` or `sim_backend="mjwarp"` to choose explicitly.

Observations are OCBench's state vectors `(B, D)`, or with `observation="rgb"` (automatic for `visual-` names) RGB frames `(B, 3, size, size)` in `[0, 1]` from `camera` (`"front"` by default; also `"front_pixels"`, `"side"`, `"ur5e/wrist"`). `state` is always the state vector and is not a restorable simulator checkpoint (`reset(state)` and `render(state)` are not supported). Actions are the 7 continuous arm and gripper joint deltas in `[-1, 1]`, and finished lanes are absorbing.

Task rewards are sparse (`1` on success, `0` otherwise), except `bowling-task1-v0`, which pays `0.1` per newly knocked pin and has no binary success condition (`transition.success` is `None`). Episodes end on success (unless `terminate_on_success=False`), task failure, leaving the workspace, or at OCBench's registered step limit. `render_frame()` and `render_goal_frame()` render `camera` at `render_size`, restoring the exact reset scene without stepping physics. Train offline from OCBench datasets with [`load_ocbench`](../datasets/trajectories.md#ocbench-datasets); the [OCBench notebook](https://github.com/latent-horizon/pytorch-world/blob/main/examples/envs/ocbench.ipynb) trains an offline TD-MPC2 baseline on `block-lite-single-task1-v0`.

## External suites

Four more suites run behind the same protocol, each through one class that takes any of the suite's task names: `DMControl`, `MetaWorld`, `ManiSkill` and `MyoSuite`. A curated set of each is registered under the suite's prefix, `list_envs(backend="dmcontrol")` and so on, and listed on the [Environments](../environments/index.md#deepmind-control-suite) page; a task outside it carries its own `<Suite>/<name>` spec, so runs are saved and summarized the same way.

```python
from torch_world.benchmarks import run_experiment
from torch_world.envs import DMControl, MetaWorld

with DMControl("cheetah-run", observation="rgb", action_repeat=2, batch_size=8) as world:
    observation = world.reset(seed=7)    # (8, 3, 64, 64)
    result = run_experiment(world)

with MetaWorld("pick-place-v3", batch_size=8) as world:
    world.show_env()                     # the reset scene, with its sampled goal marker
```

| | `DMControl` | `MetaWorld` | `ManiSkill` | `MyoSuite` |
|---|---|---|---|---|
| extra | `dmcontrol`, Python 3.12 or earlier | `metaworld` | `maniskill`; on Linux, x86_64 with Python 3.12 or earlier | `myosuite`, apart from `benchmark` |
| names | `"domain-task"`, e.g. `"cheetah-run"` | v3 tasks, e.g. `"pick-place-v3"` | registered IDs, e.g. `"PickCube-v1"` | registered IDs, e.g. `"myoHandPoseRandom-v0"` |
| lanes | one environment each | one environment each | one GPU-parallel environment, or one each on CPU | one environment each |
| `state` | the observation dictionary, flattened | the goal-observable state (39) | the flattened agent and task state | MyoSuite's state, including the target |
| `observation="rgb"` | `camera`, 64 × 64 by default | `camera`, `"corner2"` by default | `camera` sensor, `"base_camera"` by default | `camera`, the model's first by default |
| reward | the suite's, in [0, 1] per step | Meta-World's dense v2 shaping | ManiSkill's `reward_mode` | MyoSuite's dense reward |
| `transition.success` | `None`: the suite has no success condition | `info["success"]` | `info["success"]` | `info["solved"]` |
| episode ends | at the time limit, 1,000 steps / `action_repeat` | on success (`terminate_on_success`), or after 500 steps | on success (`terminate_on_success`) or failure, or at the task's limit | on success (`terminate_on_success`) except in locomotion, MyoSuite's terminations, or at the task's limit |

Actions are each suite's continuous controls, rescaled from `[-1, 1]` to its bounds, and finished lanes are absorbing: they are never stepped again, or on a ManiSkill GPU batch, keep their last outcome. These suites define goals and success inside the simulator, so `state` is a snapshot, not a checkpoint: `reset(state)` and `render(state)` are not supported, and they have no `goal` observation. `run_experiment` therefore trains a reward head and plans for return, as for OGBench's single-task names. `render_goal_frame()` shows each lane's scene at reset; for the three MuJoCo suites it poses each simulation at its reset state for the frame and then restores it exactly.

`reset(seed=...)` seeds lane `b` with `seed + b`, through each suite's own generator, so seeded resets are reproducible and NumPy's global generator is untouched. Deterministic tasks, such as `myoLegWalk-v0`, start every lane in the same pose.

Ending episodes at success suits goal-reaching evaluation, but it sits awkwardly with return maximization. Meta-World, ManiSkill and MyoSuite pay dense rewards that are highest near the goal, so ending the episode there cuts off the reward stream that a return-maximizing agent is after. To train such agents, pass `terminate_on_success=False`, as TD-MPC2's own evaluations do: episodes run to the time limit, and `transition.success` still reports success at every step.

Each suite has a notebook that trains [TD-MPC2](../models/tdmpc/tdmpc2.md) online and plans with MPPI: [DMControl](https://github.com/latent-horizon/pytorch-world/blob/main/examples/envs/dmcontrol.ipynb), [Meta-World](https://github.com/latent-horizon/pytorch-world/blob/main/examples/envs/metaworld.ipynb), [ManiSkill](https://github.com/latent-horizon/pytorch-world/blob/main/examples/envs/maniskill.ipynb) and [MyoSuite](https://github.com/latent-horizon/pytorch-world/blob/main/examples/envs/myosuite.ipynb).

Each suite has a detail to know about:

- **DMControl.** `action_repeat` repeats each action and sums its rewards. The quadruped domain observes from camera 2, as in DreamerV3 and TD-MPC2; every other domain observes from camera 0. `**task_kwargs`, such as `time_limit`, go to the suite's task.
- **MetaWorld.** Tasks follow the goal-observable MT1 setup: every reset samples a new object and goal placement, instead of cycling through MT1's 50 fixed ones. Meta-World's corner cameras render upside down, so their frames are flipped upright. With the `benchmark` extra, the resolver selects Meta-World 3.0, the release that accepts MuJoCo 3.6. Later releases pin MuJoCo 3.3.0.
- **ManiSkill.** With CUDA, the batch is one GPU-parallel environment; otherwise, or with `sim_backend="physx_cpu"`, each lane runs its own CPU environment, the only kind ManiSkill's CPU simulation supports. `control_mode`, such as `"pd_ee_delta_pose"`, selects the action space. ManiSkill needs a Vulkan driver even for state observations, since its scenes build render materials: install MoltenVK on macOS, and on headless Linux a GPU driver or Mesa's software one (`mesa-vulkan-drivers`). `render_backend="none"` skips the render cameras, and frames, for faster state observations.
- **MyoSuite.** Actions are muscle activations, which MyoSuite normalizes to `[-1, 1]`. In the locomotion tasks, `solved` means the body is upright and tracking the commanded velocity at that step, so it is reported as `success` but does not end the episode. Pass `terminate_on_success` to choose for any task.

## RoboDojo

[RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo) is evaluated from its own side. Its client runs the tasks in Isaac Sim 5.1 on fixed evaluation layouts and asks an [XPolicyLab](https://github.com/XPolicyLab/XPolicyLab) policy server for actions over WebSocket. `RoboDojoPolicy` is that server's model, so a torch-world policy runs in its own environment and is scored exactly as the leaderboard scores it, with no Isaac Sim installed alongside torch-world.

`policy` is any callable from a batch of observations to actions `(B, 14)`, or to chunks `(B, H, 14)` that RoboDojo executes in order: a trained policy, or a planner over a world model. RoboDojo tasks are given in language, not as goal images, so a goal-reaching planner needs its own goal, for example the last frame of a demonstration. Add a policy folder to XPolicyLab:

```python
# XPolicyLab/policy/TorchWorld/model.py
import torch

from torch_world.evaluation import RoboDojoPolicy
from XPolicyLab.utils.process_data import get_robot_action_dim_info


class Model(RoboDojoPolicy):
    def __init__(self, cfg):
        policy = torch.load(cfg["checkpoint"], weights_only=False).eval().cuda()
        bounds = torch.load(cfg["action_bounds"])          # (low, high) of the training actions
        super().__init__(
            policy, camera="cam_head", size=64, action_type=cfg["action_type"],
            robot=get_robot_action_dim_info(cfg["env_cfg_type"]), action_bounds=bounds, device="cuda",
        )
```

Copy `deploy.py` and `deploy.yml` from XPolicyLab's `policy/DP/` (a generic chunked loop, with `eval_batch: true` for batched evaluation), then start the server and the evaluation client as RoboDojo's README describes.

| | |
|---|---|
| observations | `observation="rgb"`: `camera` frames `(B, 3, size, size)` in `[0, 1]`; `"state"`: the packed robot vector `(B, 14)` |
| actions | `[left arm (6), left gripper (1), right arm (6), right gripper (1)]`, joint targets in radians and grippers in `[0, 1]`; `action_type="ee"` uses 7-value poses for the arms |
| `action_bounds` | maps actions in `[-1, 1]` to robot units; without it the policy returns robot units |
| batching | `update_obs_batch` and `get_action_batch` serve every running RoboDojo environment in one policy call |
| `reset()` | clears the observations and calls `policy.reset()` when it exists |

Train on RoboDojo's demonstrations with [`load_robodojo`](../datasets/trajectories.md#robodojo-episodes), as the [RoboDojo notebook](https://github.com/latent-horizon/pytorch-world/blob/main/examples/envs/robodojo.ipynb) does; it resizes frames with the same function, so the policy sees the same pixels in training and evaluation. RoboDojo's target robots are dual-arm (two ARX X5 arms by default); pass another dual-arm robot's `arm_dim` and `ee_dim` as `robot`.

## LIBERO

Install `pip install -e . hf-libero==0.1.6` in a separate virtual environment. This package requires MuJoCo below 3.4 and downloads simulator assets on first use.

```python
import torch
from torch_world.envs import make

with make("LIBERO/spatial/0", batch_size=2) as env:
    print(env.instruction)
    state = env.reset(seed=1)
    next_state = env.step(torch.zeros(2, 7))
```

Each lane samples a saved initial state for the task. The state contains MuJoCo positions and velocities. By default, reset runs five zero-action steps before returning the observation, following the [LIBERO evaluation loop](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/8f1084e3132a39270c3a13ebe37270a43ece2a01/libero/lifelong/metric.py#L117-L124). These steps do not count toward the episode limit. Set `settle_steps=0` to start directly from the saved state. Set `observation="rgb"` for images from the `agentview` camera. The seven actions control translation, rotation and the gripper. Success gives reward 1 and ends the episode. The default time limit is 1,000 steps, adjustable with `max_episode_steps`.

### Load a LIBERO demonstration

Install `h5py` to read the original [LIBERO HDF5 files](https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets). The [recording script](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/master/scripts/create_dataset.py) saves each observation after the action at the same index. `load_libero` drops the first action, reward and done flag so that action `t` moves observation `t` to observation `t + 1`.

```python
from torch_world.datasets import load_libero

demo = load_libero("open_the_middle_drawer_of_the_cabinet_demo.hdf5", episode=0, size=64)
pixels = demo["observations"].float() / 255
current, following = pixels[:, :-1], pixels[:, 1:]
actions = demo["actions"]
```

For T recorded images, `observations` contains upright uint8 agent views of shape `(1, T, 3, size, size)`. The `states` tensor contains seven arm joint angles and two gripper positions per image, distinct from the simulator's full state. `actions` has shape `(1, T - 1, 7)`. `rewards` and `terminated` have shape `(1, T - 1)`. Sample windows within each demonstration to preserve terminal boundaries.

Pass `wrist=True` to `load_libero` for synchronized agent and wrist images. The first three channels are agent RGB and the last three are wrist RGB. In the simulator, `env.render_frame(camera="robot0_eye_in_hand")` reads the wrist view without changing the default camera or stepping the environment.

The original recordings mark the final sample as successful. To train on the first step that solves the task, pass a `success` callback that checks one full simulator state at a time. The loader checks the HDF5 `states` array in order. State `i` precedes action `i`, so the first successful state at index `i` corresponds to image `i - 1`. The loader keeps the first `i` images and assigns reward 1 and termination to the last retained transition. It raises `ValueError` if no transition precedes success. If no stored state satisfies the callback, the loader preserves the recorded labels because the last post-action simulator state is unavailable.

## RoboCasa

[RoboCasa](https://robocasa.ai) kitchen tasks run behind the same protocol through `RoboCasa`, which steps one upstream robosuite environment per batch lane. Its 50 target tasks are registered as `RoboCasa/<task>`; `RoboCasa(task)` builds any of its 365 tasks.

RoboCasa is not on PyPI and asserts `mujoco==3.3.1` and `numpy==2.2.5` when imported, so it lives in its own environment, as Isaac Lab does, apart from the `benchmark` extra's MuJoCo 4.1.0. Install robosuite and RoboCasa from source as [RoboCasa's guide](https://robocasa.ai/docs/build/html/introduction/installation.html) describes, download its kitchen assets (`python -m robocasa.scripts.download_kitchen_assets`, 23 GB once extracted), then torch-world with the `robocasa` extra for the dataset loader. On recent macOS, the pinned `scipy==1.15.3` wheel fails to load; install `scipy>=1.16` over it.

```python
from torch_world.benchmarks import run_experiment
from torch_world.envs import RoboCasa

with RoboCasa("OpenDrawer", split="target", batch_size=4) as world:
    observation = world.reset(seed=7)    # (4, 3, 128, 128) from the left agent-view camera
    world.instruction                    # one language instruction per lane
    result = run_experiment(world)       # a reward head on frozen latents, scored by RoboCasa's success check
```

| | |
|---|---|
| observations | `camera` frames `(B, 3, size, size)` in `[0, 1]`, flipped upright, or `observation="state"`: the robot's proprioception `(B, D)`; object poses vary in number across kitchens and are left out |
| actions | RoboCasa's 12 controls in `[-1, 1]`: end-effector position and rotation deltas, gripper, base motion (3), torso, base/arm mode |
| episodes | end when `_check_success()` passes, reward 1; truncated at the task's horizon from RoboCasa's dataset registry |
| `split` | `"target"`: the 10 target kitchens and held-out objects; `"pretrain"`: the 2,500 pretraining scenes |
| `state` | the robot's proprioception, whatever the observation; not a simulator checkpoint |

`reset(scenes=[load_robocasa_scene(root, episode)])` starts each lane from a recorded demonstration instead: its kitchen, objects and initial simulator state, restored as RoboCasa's playback script does. The demonstration's frames are then reachable goals, so a planner can be scored on held-out demonstrations by RoboCasa's own success check, as the [RoboCasa notebook](https://github.com/latent-horizon/pytorch-world/blob/main/examples/envs/robocasa.ipynb) does. Replaying a demonstration's actions from its scene reaches success, which checks the restore and the action order end to end.

Tasks are given in language, `instruction`, so there is no `goal`: `run_experiment` fits a reward head and `render_goal_frame()` shows the kitchen at reset, labeled with the instruction. Seeded resets are reproducible: the kitchen, objects and robot noise come from RoboCasa's seeded generator, and each lane keeps its own stream of NumPy's global generator, which RoboCasa draws counter colors from. Every reset rebuilds the kitchen, which takes seconds per lane. On macOS, robosuite renders through GLFW contexts, and with several RoboCasa environments in one process all but the last return corrupted images, so `RoboCasa` refuses `batch_size > 1` with pixel observations there; use Linux with `MUJOCO_GL=egl` for batches. Train on its demonstrations with [`load_robocasa`](../datasets/trajectories.md#robocasa-demonstrations).

## Visual quality

`quality="high"` is the default for all 28 new tasks. Model observations and notebook presentation frames have separate sizes:

| Preset | RGB model input | Presentation / GIF frame | Rendering |
|---|---:|---:|---|
| `low` | 32 × 32 | 160 × 160 | No physics shadows or multisampling |
| `medium` | 64 × 64 | 320 × 320 | Shadows, 2× MuJoCo multisampling |
| `high` | 128 × 128 | 512 × 512 | Shadows, 4× MuJoCo multisampling; 2× per-axis Franka supersampling |

```python
with FrankaCubeLift(quality="high", camera="task", observation="rgb") as world:
    world.show_env()
# Lower model cost without reducing preview/GIF clarity:
with Maze(quality="high", size=32, render_size=512) as world:
    world.show_env()
```

Puzzles use antialiased, cached sprites with distinct silhouettes and square cells. MuJoCo uses model cameras fitted to the start/GT geometry and contrasting task objects. Free-flight presentation cameras expand to include the current robot pose when it leaves those bounds; model observations retain their fixed view. Free-flight scenes use directional lights so vehicles remain illuminated as they gain altitude. Franka uses Isaac Lab's Newton Warp camera renderer with the articulated robot meshes. These settings improve visual detail; they do not change the physics timestep, solver accuracy, collision geometry, rewards, or success thresholds. Newton pendulum/acrobot views remain schematic.

Presentation frames are stored as `uint8`, independently of floating-point model observations.

## Swap the model and planner

`examples/envs/` contains one concise notebook per task, in one folder per category (`puzzles/`, `control/`, `navigation/`, `manipulation/`); the [Environments](../environments/index.md) page links each one. Each executed notebook links its measured run artifacts and episode visuals. All use the same library runner and plots. The [custom model notebook](https://github.com/latent-horizon/pytorch-world/blob/main/examples/envs/custom_model_three_envs.ipynb) defines a small residual world model and compares it with the imported LeWM baseline on Maze, KeyDoor, and Sokoban, with GT references, episode GIFs, and a campaign summary CSV.

```python
from torch_world.benchmarks import observation_encoder, run_experiment, show_results
from torch_world.envs import Maze
from torch_world.models import LeWM
from torch_world.planning import CEM

def model_factory(observation_shape, action_dim):
    return LeWM(
        observation_encoder(observation_shape), action_dim, embed_dim=32, history=1,
        depth=2, num_heads=4, head_dim=8, mlp_dim=64, proj_dim=64, dropout=0,
    )

def planner_factory(action_dim):
    return CEM(8, action_dim, num_samples=96, num_elites=12, iterations=3, bounds=(-1, 1))

world = Maze(quality="high")
result = run_experiment(
    world, model_factory=model_factory, planner_factory=planner_factory,
    seed=7, updates=400, output_dir="runs/benchmarks",
)
show_results(result)
world.close()
```

Replace `model_factory` to compare another `WorldModel`; the environment does not know about LeWM. The factory returns a trainable model supporting `forward(observations, actions)["loss"]`, `encode`, `predict`, `rollout`, and `cost`. This compact protocol uses two observations per training example and requires `history=1`. The default encoder accepts RGB or state vectors; the result records which was used. A user model can supply its own encoder. `model_config` records additional user-defined hyperparameters. `functools.partial` factories are supported; their bound arguments are recorded automatically. Saved planner settings reflect the effective objective used during evaluation.

Native puzzle data enumerates reachable nonterminal states and samples random actions. Protocol `one-step-world-model-v2` uses continuous uniform controls in `[-1, 1]`, including waits, decoded by the same function as online stepping. Earlier v1 archives used only full-strength cardinal moves; compare protocol versions separately. Training and holdout **starting states** are disjoint, although successor images may overlap. This is coverage-oriented offline data, not random-policy occupancy or an expert demonstration dataset. Other tasks use separate collection seeds. Padding is removed before training. Model factories receive the same data for a given task/seed.

At each evaluation seed, the runner resets the environment and calls `planner.reset()` if available. For goal-renderable tasks, it encodes the new goal once per episode. The saved reference frame comes from the first recorded evaluation episode. Other tasks fit a reward head on frozen model embeddings, then plan the predicted rewards and report actual simulator returns. Sparse-reward data can contain no successes, so that head may be uninformative; inspect measured returns rather than assuming a working controller. Latent MSE values are comparable against persistence **within** a model, not across differently scaled latent spaces.

The default 400 updates, four evaluation seeds, and 60 steps are a pipeline-validation budget. Fixed puzzles repeat a single initial state; confidence intervals reflect policy randomness on that level, not generalization to new levels. `show_results` uses `plots.curves`, `plots.bars`, `plots.images`, and `plots.episodes`; all 28 built-in tasks have RGB presentation frames and GIFs, including state-trained Franka tasks. User environments without a visual renderer retain vector trajectories. GIF subsampling always retains the final observation and labels frames with their original episode steps. Tasks without a success signal omit success metrics instead of reporting failure.

## Saved runs

Set `output_dir` to save each run independently:

```text
runs/benchmarks/<environment>/<model>/<UTC-time>-<unique-id>/
    config.json       # factories, environment settings, optimizer, planner, seeds, budgets
    metrics.json      # prediction metrics and per-policy/per-seed outcomes
    training.csv      # update, loss
    episodes.pt       # first evaluation seed per policy, tensor-only snapshots
    target.pt         # GT reference, independent of achieved observations
    <policy>.gif      # RGB episode with a persistent GT panel
    manifest.json     # schema version, package versions, file checksums; written last
```

Runs never overwrite one another. An interrupted run has no manifest and is excluded from summaries. `summarize_runs` verifies file hashes before reading results. Load episode tensors with `torch.load(path, weights_only=True)`. Factories and architecture are recorded; keep custom factory source code and checkpoints under your own version control when exact model reconstruction is required. The current validation runner saves observations and scores, not trained model checkpoints.

A later benchmark is a loop over tasks, models, and seeds using the same runner:

```python
from torch_world.benchmarks import run_experiment, write_summary

for task in ("Maze-v0", "KeyDoor-v0", "Sokoban-v0"):
    for seed in (7, 8, 9):
        run_experiment(task, seed=seed, output_dir="runs/benchmarks")

rows = write_summary("runs/benchmarks", "runs/benchmark-summary.csv")
```

Use `load_run(run_directory)` to verify and reload a saved run, then `show_results(result)` to redisplay its tables, GT and episodes without training again.

The CSV has one row per completed run/policy. Keep environments, observation modalities, training budgets and protocols separate when comparing; do not average raw returns across unrelated tasks.

## GT and reference episodes

Every result filmstrip and GIF includes a reference labeled **GT**. Franka reach uses a visible green marker labeled **GT · green target**. Push/lift GT places the object at its target and restores the simulator immediately afterward; the unchanged arm is not a solved manipulation demonstration. `env.render_goal_frame()` returns the visual reference without stepping physics, while `render_target()` retains the model-observation interface. It represents the success condition, not a model prediction.

```python
from torch_world.envs import KeyDoor, PegInsertion

with KeyDoor() as world:
    world.show_success()  # verified search-based reference episode + GT

with PegInsertion() as world:
    world.show_success(path="runs/references/peg_insertion.gif")  # verified episode GIF + GT
    # world.show_success(policy=my_controller)  # replay and verify a controller
```

`show_success()` always displays an episode GIF. It resets the world, executes real actions, and checks the simulator's success flag before displaying or saving anything. GT remains visible throughout. A failed or unavailable reference raises `ValueError`; the function never substitutes a static target illustration.

Puzzles use exact search. MuJoCo and Newton tasks replay recorded reference actions, verified again on each invocation; differential parking uses feedback to correct heading drift. Franka tasks use feedback controllers with simulator kinematics and contact physics. These privileged references never enter the LeWM benchmark scores. The Franka arm maps normalized actions to the robot asset's joint limits, so reaching and grasping targets are accessible.

**Default coverage:** 27 of the 28 tasks have verified reference episodes. DoubleCartpole still requires a supplied controller; its notebook marks the reference as pending. Recorded plans target the default physics settings and seed 7. Modified settings are still checked for success on every replay.

Reference episodes can be longer than the model evaluation budget. Parking, reaction-wheel swing-up, and acrobot swing-up need additional time. The helper temporarily extends the reference episode limit, restores the caller's limit afterward, and samples long videos while preserving actual simulator step numbers and the terminal frame. `path=` optionally saves the GIF; experiment budgets and scores remain separate.

A supplied `policy` receives batched observations and returns normalized actions. Contributors can implement `reference_policy()` to return a fresh controller after reset. A controller may expose `max_steps` to set its demonstration budget. Implement RGB `render_frame()` and `render_goal_frame()` even when model observations are state vectors. The controller may read privileged simulator state to illustrate the task, but it must succeed through ordinary `step()` calls.

Refresh notebook demonstrations without retraining their models:

```bash
python examples/envs/render_references.py Maze-v0
```

This writes the GIF and provenance under `runs/references/<environment>/<timestamp>/` and updates only the notebook's reference output. Baseline results are preserved.

## Original environments

The registry also includes five benchmark recipes for the original environments: `PointMass-v0`, `Macaw-v0`, `PushT-v0`, `RobotCube-v0` (UR10e) and `RobotCubeSO101-v0`. Their notebooks use the same imported LeWM/CEM baseline, replaceable factories, result tables, GT panels and episode GIFs. Use the classes directly:

```python
from torch_world.envs import Macaw, PointMass, RobotCube
from torch_world.benchmarks import run_experiment, show_results

world = Macaw(size=128, quality="high")  # or PointMass(...), RobotCube(...)
world.show_env()
result = run_experiment(world, output_dir="runs/benchmarks")
world.show_success()
show_results(result)
world.close()
```

These recipes use fixed GT throughout an experiment and random-action training data. PointMass, Macaw and RobotCube keep seeded random starts. PushT uses a fixed symmetric translation task, not the full random-pose distribution. RobotCube benchmark success additionally requires released fingers and tool withdrawal; the original class's scoring is unchanged. Its notebook camera shows the whole arm, while model inputs retain the original task camera. Set `presentation_camera="task"` to use that view in GIFs too. Set constructor options directly, for example `RobotCube(robot="so101", camera="wrist", size=128)`.

`PushT()` supports the same workflow. All four classes preserve their original positional arguments, simulation methods and frame-sequence `collect()` API. The runner borrows a cached episode view of the same world, adding fixed goals, aligned transitions and episode limits; it leaves the world open afterward. Use `world.as_benchmark()` to access that protocol directly. `observation="state"` configures the benchmark view; original simulation methods still return pixels. `quality` and `render_size` control presentation; `size` retains its original observation default, so the notebooks explicitly select 128 pixels. String recipes through `make()` remain supported.

## Hardware models

Macaw's presentation frames preserve the animated wing phase; its GT is the gliding pose. A single frame does not reveal phase, so the shared `history=1` experiment has a known limitation here. The original scripted play-data collectors remain available independently of this random-action benchmark protocol.

Most MuJoCo tasks use primitive geometry for controlled experiments, including explicitly constrained planar systems. `PickPlace` and `BlockStack` use the articulated Robotiq 2F-85 hardware model on a Cartesian stage. Its meshes, inertias, four-bar linkages, tendon drive and contact pads are packaged locally, with the upstream BSD license and pinned provenance in `torch_world/envs/assets/robotiq_2f85/`. The surrounding tasks are our own implementation. Isaac Lab tasks use the articulated Franka asset. These are validation environments, not claims of sim-to-real fidelity.
