"""Which world model reaches OGBench's cube goals, and does the robot's own state help it grasp?

    python compare.py train --task cube-single --method dinowm-proprio
    python compare.py evaluate --task cube-single --method lewam
    python compare.py aggregate
    python compare.py train --task cube-single --method lewam --smoke

Four methods, each trained for 10,000 updates of 64 windows of OGBench's play data:

- ``dinowm``: the ``DINOWM`` predictor (a history of three chunks of five actions) over frozen DINOv2 ViT-S/14 patch
  features at 112 x 112, planned with the CEM of ``run.py`` (one held action per chunk of five, replanned after two
  chunks) toward the goal's features by squared distance, as DINO-WM plans.
- ``dinowm-proprio``: the same, also given the robot's 14 joint positions (six arm joints and the gripper's eight),
  standardized, embedded and predicted with the image; the cost adds ``ALPHA`` times the squared distance of the
  predicted joint embedding to the goal's.
- ``robojepa``: the ``RoboJEPA`` models over DINOv2 that ``run.py`` trained (``runs/<task>/dinov2``), planned as in
  ``run.py``.
- ``lewam``: ``LeWAM`` on its reference path (``forward_windows``): its own ResNet18 keypoint encoder trained jointly
  from 224 x 224 upsampled frames, three history frames five steps apart, dynamics over two chunks of five and a
  flow-matching policy over the ten actions. Its goal is a frame 1 to ``GOAL_SPAN`` steps after the current one in the
  same episode, as the play data has no task ends. It trains and runs in float32, as its flow interpolation needs
  float32 latents. It acts with its policy alone (``LeWAMPlanner()``), running five actions before acting again.

``evaluate`` runs three tests and writes ``runs/<task>/<method>/seed0/closed_loop.json`` (``smoke/`` with
``--smoke``):

- ``data``: the goal is a held-out frame 25 steps ahead with its joint state, the robot gets 50 steps, and success
  is every cube within 4 cm of its goal position (``diagnose.py``'s protocol).
- ``subgoals``: OGBench's evaluation goals, with the frame and joint state of OGBench's scripted oracle 25 steps
  further along its solution as the goal, advanced every 50 steps (``oracle.py``'s protocol); success is OGBench's.
- ``benchmark``: OGBench's evaluation goals as OGBench gives them, an image without joint state, so
  ``dinowm-proprio`` plans by the visual distance alone; OGBench's success within its step limit.

``aggregate`` collects every finished evaluation into ``compare.csv``, with 95% Wilson intervals, and draws
``figures/success.png``.
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from diagnose import CUBES, THRESHOLD, Worlds, cubes, starts
from diagnose import load as load_robojepa
from oracle import STRIDE, make, solve
from run import FRAMESKIP, PLAN_BATCH, PLANNER, TASKS, WINDOW
from run import encode as encode_robojepa
from run import policy as robojepa_policy
from torch import nn
from torch.utils.data import DataLoader, Dataset, RandomSampler

from torch_world import metrics
from torch_world.datasets import TrajectoryDataset, load_ogbench
from torch_world.models import DINOWM, LeWAM, LeWAMEncoder
from torch_world.nn.encoders import PatchTokens
from torch_world.planning import CEM, LeWAMPlanner, RecedingHorizon
from torch_world.utils import fit

ROOT = Path(__file__).parent
METHODS = ("robojepa", "dinowm", "dinowm-proprio", "lewam")
TRAINED = ("dinowm", "dinowm-proprio", "lewam")
JOINTS, ALPHA, HORIZON, GOAL_SPAN = 14, 1.0, 25, 100
LEWAM_HISTORY, LEWAM_STATES = 3, 2
IMAGENET = torch.tensor([0.485, 0.456, 0.406])[:, None, None], torch.tensor([0.229, 0.224, 0.225])[:, None, None]
SCALE = {
    "name": "seed0",
    "steps": 10000,
    "batch": 64,
    "data_episodes": 32,
    "oracle_episodes": 4,
    "task_ids": (1, 2, 3, 4, 5),
}
SMOKE = {"name": "smoke", "steps": 20, "batch": 8, "data_episodes": 2, "oracle_episodes": 1, "task_ids": (1,)}
TESTS = {
    "data": "data goals, 25 steps ahead",
    "subgoals": "OGBench goals via oracle frames",
    "benchmark": "OGBench goals",
}
LABELS = {"robojepa": "RoboJEPA", "dinowm": "DINO-WM", "dinowm-proprio": "DINO-WM + joints", "lewam": "LeWAM"}
COLORS = {"robojepa": "#f47230", "dinowm": "#9c9c9c", "dinowm-proprio": "#257de0", "lewam": "#00b894"}


class LeWAMFrames(nn.Module):
    """``LeWAMEncoder`` on 64 x 64 frames (uint8 or in [0, 1]), upsampled to its 224 x 224 input and normalized."""

    def __init__(self):
        super().__init__()
        self.encoder = LeWAMEncoder()

    def forward(self, pixels):
        x = pixels.float() / 255 if pixels.dtype == torch.uint8 else pixels
        x = F.interpolate(x, size=224, mode="bilinear", align_corners=False)
        return self.encoder((x - IMAGENET[0].to(x)) / IMAGENET[1].to(x))


class LeWAMWindows(Dataset):
    """Windows for ``LeWAM.forward_windows``: history frames ``FRAMESKIP`` steps apart ending at step ``t``, the frames
    one and two chunks after it, the ten actions from ``t`` and a goal frame 1 to ``GOAL_SPAN`` steps after ``t``."""

    def __init__(self, observations, actions):
        self.observations, self.actions = observations, actions
        self.first = (LEWAM_HISTORY - 1) * FRAMESKIP
        self.count = observations.size(1) - self.first - LEWAM_STATES * FRAMESKIP - 1

    def __len__(self):
        return self.observations.size(0) * self.count

    def __getitem__(self, i):
        e, t = divmod(i, self.count)
        t += self.first
        last = self.observations.size(1) - 1
        goal = min(t + int(torch.randint(1, GOAL_SPAN + 1, (1,))), last)
        return {
            "history": self.observations[e, t - self.first : t + 1 : FRAMESKIP],
            "future": self.observations[e, t + FRAMESKIP : t + LEWAM_STATES * FRAMESKIP + 1 : FRAMESKIP],
            "actions": self.actions[e, t : t + LEWAM_STATES * FRAMESKIP],
            "goal": self.observations[e, goal],
        }


class LeWAMWindowLoss(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, history, future, actions, goal):
        return self.model.forward_windows(history, future, actions, goal_pixels=goal)


def build(method):
    if method == "lewam":
        return LeWAM(
            LeWAMFrames(),
            action_dim=5,
            history=LEWAM_HISTORY,
            chunk_size=LEWAM_STATES * FRAMESKIP,
            frameskip=FRAMESKIP,
            num_states=LEWAM_STATES,
            feature_dim=64,
            projector_norm="batch",
        )
    return DINOWM(
        PatchTokens.from_hub("dinov2_vits14", size=112),
        num_patches=64,
        embed_dim=384,
        action_dim=5 * FRAMESKIP,
        proprio_dim=JOINTS if method == "dinowm-proprio" else 0,
        history=WINDOW - 1,
    )


def out_dir(task, method, name="seed0"):
    return ROOT / "runs" / task / method / name


def loader(task, method, scale):
    episodes = load_ogbench(TASKS[task][1], info=True)
    joints = episodes["qpos"][..., :JOINTS].float()
    mean, std = joints.mean((0, 1)), joints.std((0, 1)).clamp(min=1e-3)
    if method == "lewam":
        windows = LeWAMWindows(episodes["observations"], episodes["actions"])
    else:
        windows = TrajectoryDataset(
            {"pixels": episodes["observations"], "actions": episodes["actions"], "proprio": (joints - mean) / std},
            window=WINDOW,
            frameskip=FRAMESKIP,
        )
    generator = torch.Generator().manual_seed(0)
    sampler = RandomSampler(windows, num_samples=scale["steps"] * scale["batch"], generator=generator)
    return DataLoader(windows, batch_size=scale["batch"], sampler=sampler, num_workers=4), mean, std


def train(task, method, scale, device):
    tic = time.time()
    torch.manual_seed(0)
    batches, mean, std = loader(task, method, scale)
    model = build(method)
    if method == "lewam":
        trained, inputs = LeWAMWindowLoss(model), lambda b: (b["history"], b["future"], b["actions"], b["goal"])
    else:
        proprio = method == "dinowm-proprio"
        trained, inputs = model, lambda b: (b["pixels"], b["actions"], b["proprio"] if proprio else None)
    precision = None if method == "lewam" else "bf16"
    log = fit(trained, batches, epochs=1, lr=3e-4, weight_decay=0.04, inputs=inputs, device=device, precision=precision)
    out = out_dir(task, method, scale["name"])
    out.mkdir(parents=True, exist_ok=True)
    frozen = "encoder." if method != "lewam" else None
    state = {k: v for k, v in model.state_dict().items() if frozen is None or not k.startswith(frozen)}
    torch.save(state, out / "model.pt")
    training = {
        "joints_mean": mean.tolist(),
        "joints_std": std.tolist(),
        "losses": {k: v[::50] for k, v in log.items()},
        "steps": scale["steps"],
        "minutes": round((time.time() - tic) / 60, 1),
    }
    (out / "training.json").write_text(json.dumps(training))
    print(task, method, "trained in", training["minutes"], "min", flush=True)


def autocast(device):
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")


class DINOWMAgent:
    """Plans with CEM over one held action per chunk; the cost is the visual squared distance to the goal plus
    ``alpha`` times that of the joint embedding, with ``alpha`` 0 when the goal has no joint state."""

    def __init__(self, model, joints, device):
        self.model, self.joints, self.device = model, joints, device
        self.joint_dims = model.proprio_encoder.out_features if model.proprio_encoder is not None else 0

    @torch.no_grad()
    def encode(self, pixels, qpos):
        proprio = self.joints(qpos)[:, None].to(self.device) if self.joint_dims else None
        with autocast(self.device):
            return self.model.encode(pixels[:, None].to(self.device), proprio)[:, 0].float()

    def rollout(self, z, actions):
        return self.model.rollout(z, actions.repeat(1, 1, FRAMESKIP))

    def cost(self, z, goal):
        gap = (z[:, -1] - goal).square().mean(1)
        visual = gap[:, : gap.size(1) - self.joint_dims].mean(1)
        if not self.joint_dims:
            return visual
        return visual + self.alpha * gap[:, -self.joint_dims :].mean(1)

    def controller(self, goal, goal_joints):
        self.alpha = ALPHA if goal_joints else 0.0
        cem = CEM(action_dim=5, bounds=(-1, 1), **{k: v for k, v in PLANNER.items() if k != "execute"})

        @torch.no_grad()
        def plan(observation):
            z = self.encode(*observation)[:, None]
            with autocast(self.device):
                plans = [cem(self, *batch) for batch in zip(z.split(PLAN_BATCH), goal.split(PLAN_BATCH))]
            return torch.cat(plans).float().cpu().repeat(1, 1, FRAMESKIP)

        return RecedingHorizon(plan, action_dim=5, execute=PLANNER["execute"])


class RoboJEPAAgent:
    """``run.py``'s RoboJEPA over DINOv2 and its planner; it sees images only."""

    def __init__(self, model, device):
        self.model, self.device = model, device

    def encode(self, pixels, qpos):
        return encode_robojepa(self.model, pixels[:, None], self.device)[:, 0]

    def controller(self, goal, goal_joints):
        act = robojepa_policy(self.model, 5, goal, self.device)
        return lambda observation: act(observation[0].float() / 255)


class LeWAMAgent:
    """LeWAM's policy (``LeWAMPlanner()``) from three frames ``FRAMESKIP`` steps apart, the earliest repeated at the
    start of an episode; it runs ``FRAMESKIP`` actions of each sampled chunk, then samples again."""

    def __init__(self, model, device):
        self.model, self.device, self.planner = model, device, LeWAMPlanner()

    @torch.no_grad()
    def encode(self, pixels, qpos):
        return self.model.encode(pixels[:, None].to(self.device))[:, 0]

    def controller(self, goal, goal_joints):
        history, queue = [], []

        @torch.no_grad()
        def act(observation):
            if not queue:
                history.append(self.encode(*observation))
                del history[:-LEWAM_HISTORY]
                z = torch.stack([history[0]] * (LEWAM_HISTORY - len(history)) + history, dim=1)
                chunk = self.planner(self.model, z, goal).cpu()
                queue.extend(chunk[:, :FRAMESKIP].unbind(1))
            return queue.pop(0)

        return act


def agent(task, method, name, device):
    if method == "robojepa":
        return RoboJEPAAgent(load_robojepa(task, "dinov2", device, 5), device)
    model = build(method)
    model.load_state_dict(torch.load(out_dir(task, method, name) / "model.pt", map_location="cpu"), strict=False)
    model = model.to(device).eval()
    if method == "lewam":
        return LeWAMAgent(model, device)
    training = json.loads((out_dir(task, method, name) / "training.json").read_text())
    mean, std = torch.tensor(training["joints_mean"]), torch.tensor(training["joints_std"])
    return DINOWMAgent(model, lambda qpos: (qpos[..., :JOINTS].float() - mean) / std, device)


@torch.no_grad()
def encode_many(agent, pixels, qpos):
    return torch.cat([agent.encode(p, q) for p, q in zip(pixels.split(256), qpos.split(256))])


def observe(envs):
    pixels = torch.from_numpy(np.stack([env.compute_observation() for env in envs])).permute(0, 3, 1, 2)
    return pixels, torch.from_numpy(np.stack([env._data.qpos.copy() for env in envs]))


@torch.no_grad()
def closed_loop(agent, envs, goals, budgets, reached, goal_joints):
    """Success ``(B,)`` of ``agent`` in ``envs`` toward the latents ``goals(t)`` at step ``t``, each within its
    budget, judged by ``reached(envs)`` after every step."""
    goal = goals(0).clone()
    act = agent.controller(goal, goal_joints)
    success = torch.zeros(len(envs), dtype=torch.bool)
    for t in range(int(budgets.max())):
        goal.copy_(goals(t))
        for env, action in zip(envs, act(observe(envs)).numpy()):
            env.step(action.astype(np.float64))
            env._reset_next_step = False
        success |= reached(envs) & (t < budgets)
    return success


def data_test(task, agent, scale):
    val = load_ogbench(TASKS[task][1], split="val", info=True)
    chosen = starts(task, val, HORIZON, scale["data_episodes"])
    e, s = torch.tensor([c[0] for c in chosen]), torch.tensor([c[1] for c in chosen])
    goal_q = val["qpos"][e, s + HORIZON].double()
    goal = encode_many(agent, val["observations"][e, s + HORIZON], goal_q)
    worlds = Worlds(task, len(chosen))
    worlds.set(val["qpos"][e, s], val["qvel"][e, s])

    def reached(envs):
        gap = (cubes(worlds.qpos(), CUBES[task]) - cubes(goal_q, CUBES[task])).norm(dim=-1)
        return (gap < THRESHOLD).all(-1)

    budgets = torch.full((len(chosen),), 2 * HORIZON)
    return closed_loop(agent, worlds.envs, lambda t: goal, budgets, reached, goal_joints=True)


def ogbench_envs(runs, task):
    envs = [make(task, r["task_id"], r["seed"])[0] for r in runs]
    return [env.unwrapped for env in envs], torch.tensor([env.spec.max_episode_steps for env in envs])


def succeeded(envs):
    return torch.tensor([bool(env._success) for env in envs])


def subgoal_test(task, runs, agent):
    lengths = torch.tensor([len(r["frames"]) - 1 for r in runs])
    paths = [encode_many(agent, r["frames"], r["qpos"]) for r in runs]

    def goals(t):
        index = torch.clamp(torch.full_like(lengths, STRIDE * (t // (2 * STRIDE) + 1)), max=lengths)
        return torch.stack([p[i] for p, i in zip(paths, index.tolist())])

    envs, _ = ogbench_envs(runs, task)
    return closed_loop(agent, envs, goals, 2 * lengths + 2 * STRIDE, succeeded, goal_joints=True)


def benchmark_test(task, runs, agent):
    images = torch.stack([r["goal"] for r in runs])
    goal = encode_many(agent, images, torch.stack([r["qpos"][0] for r in runs]))
    envs, limits = ogbench_envs(runs, task)
    return closed_loop(agent, envs, lambda t: goal, limits, succeeded, goal_joints=False)


def evaluate(task, method, scale, device):
    tested = agent(task, method, scale["name"], device)
    runs = [r for r in solve(task, scale["task_ids"], scale["oracle_episodes"], 1500) if r["solved"]]
    results = {}
    for test, run_test in (
        ("data", lambda: data_test(task, tested, scale)),
        ("subgoals", lambda: subgoal_test(task, runs, tested)),
        ("benchmark", lambda: benchmark_test(task, runs, tested)),
    ):
        tic = time.time()
        results[test] = run_test().tolist()
        print(task, method, test, f"{sum(results[test])}/{len(results[test])}", f"{(time.time() - tic) / 60:.1f} min")
    out = out_dir(task, method, scale["name"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "closed_loop.json").write_text(json.dumps(results))


def aggregate():
    rows = []
    for task in CUBES:
        for method in METHODS:
            path = out_dir(task, method) / "closed_loop.json"
            if not path.exists():
                continue
            for test, success in json.loads(path.read_text()).items():
                rate = metrics.success_rate(torch.tensor(success, dtype=torch.bool))
                rows.append(
                    {
                        "task": task,
                        "method": method,
                        "test": test,
                        "episodes": rate.n,
                        "successes": sum(success),
                        "success": round(rate.value, 4),
                        "success_low": round(rate.low, 4),
                        "success_high": round(rate.high, 4),
                    }
                )
    with (ROOT / "compare.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    figure(rows, ROOT / "figures" / "success.png")


def figure(rows, path):
    import matplotlib.pyplot as plt

    cells = {(r["task"], r["method"], r["test"]): r for r in rows}
    fig, axes = plt.subplots(1, len(TESTS), figsize=(10, 3.8), sharey=True)
    for ax, (test, title) in zip(axes, TESTS.items()):
        for i, task in enumerate(CUBES):
            for j, method in enumerate(METHODS):
                row = cells.get((task, method, test))
                if row is None:
                    continue
                x = i + (j - (len(METHODS) - 1) / 2) * 0.2
                label = LABELS[method] if ax is axes[0] and i == 0 else None
                ax.bar(x, row["success"], width=0.18, color=COLORS[method], label=label)
                ax.text(x, row["success_high"] + 0.02, f"{row['success']:.0%}", ha="center", fontsize=7)
                ax.errorbar(
                    x, row["success"], yerr=[[row["success"] - row["success_low"]], [row["success_high"] - row["success"]]],
                    color="#4a4a4a", elinewidth=1, capsize=0,
                )  # fmt: skip
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_xticks(range(len(CUBES)), CUBES)
        ax.set_ylim(0, 1.08)
        ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("success rate (95% Wilson interval)", fontsize=8)
    fig.legend(loc="upper center", ncol=len(METHODS), fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=160)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("train", "evaluate", "aggregate"))
    parser.add_argument("--task", choices=CUBES, default="cube-single")
    parser.add_argument("--method", choices=METHODS, default="dinowm-proprio")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scale = SMOKE if args.smoke else SCALE
    if args.command == "train":
        if args.method not in TRAINED:
            parser.error(f"{args.method} is trained by run.py")
        train(args.task, args.method, scale, device)
    elif args.command == "evaluate":
        evaluate(args.task, args.method, scale, device)
    else:
        aggregate()


if __name__ == "__main__":
    main()
