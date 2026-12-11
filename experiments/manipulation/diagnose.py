"""Why the trained models reach no goal: what the goal cost measures, and how far a goal can be.

    python diagnose.py                        # both cube tasks, every encoder
    python diagnose.py --tasks cube-single --smoke

On OGBench's cube tasks, whose validation episodes record the simulator state, it writes ``diagnose_cost.csv`` and
``diagnose_reach.csv``:

- ``cost``: over 4,096 random pairs of held-out frames, the Spearman correlation of each encoder's latent distance
  (the planner's goal cost) with the distance between the two frames' arm joints, and with the distance between their
  cube positions.
- ``reach``: the simulator is set to the state of a held-out frame, and the goal is the frame ``K`` = 25, 50 or 100 steps
  later in the same episode, chosen so that the cubes rest on the table and the robot is still at the start, and a cube
  moves more than 4 cm between them. Each policy runs for ``2K`` steps;
  it succeeds when every cube is within 4 cm of its goal position, OGBench's own criterion. Policies: the models with
  the closed-loop planner of ``run.py``, random actions, and replaying the recorded actions (which checks that setting
  the state reproduces the data). It also records how much of the start-to-goal gap of the arm and of the cubes is left
  at the end.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from run import ENCODERS, TASKS, build, encode, policy

from torch_world.datasets import load_ogbench

ROOT = Path(__file__).parent
CUBES = {"cube-single": 1, "cube-double": 2}
HORIZONS, EPISODES, PAIRS, THRESHOLD = (25, 50, 100), 32, 4096, 0.04
SMOKE = {"episodes": 2, "pairs": 64, "horizons": (25,)}


def cubes(qpos, n):
    """Cube positions ``(..., n, 3)`` from states whose last ``7 n`` entries are the cubes' free joints."""
    return qpos[..., -7 * n :].unflatten(-1, (n, 7))[..., :3]


def arm(qpos):
    return qpos[..., :6]


def ranks(x):
    return x.argsort().argsort().double()


def spearman(a, b):
    a, b = ranks(a), ranks(b)
    return float(torch.corrcoef(torch.stack([a, b]))[0, 1])


def load(task, method, device, action_dim):
    model = build(method, action_dim).to(device)
    state = torch.load(ROOT / "runs" / task / method / "seed0" / "model.pt", map_location=device)
    model.load_state_dict(state, strict=False)
    return model.eval()


@torch.no_grad()
def cost_rows(task, val, device, pairs):
    generator = torch.Generator().manual_seed(0)
    n, t = val["observations"].shape[:2]
    a = (torch.randint(n, (pairs,), generator=generator), torch.randint(t, (pairs,), generator=generator))
    b = (torch.randint(n, (pairs,), generator=generator), torch.randint(t, (pairs,), generator=generator))
    qa, qb = val["qpos"][a].double(), val["qpos"][b].double()
    arm_gap = (arm(qa) - arm(qb)).norm(dim=-1)
    cube_gap = (cubes(qa, CUBES[task]) - cubes(qb, CUBES[task])).norm(dim=-1).sum(-1)
    rows = []
    for method in ENCODERS:
        model = load(task, method, device, val["actions"].shape[-1])
        za = torch.cat([encode(model, o[:, None], device)[:, 0] for o in val["observations"][a].split(512)])
        zb = torch.cat([encode(model, o[:, None], device)[:, 0] for o in val["observations"][b].split(512)])
        cost = (za - zb).abs().flatten(1).mean(1).double().cpu()
        rows.append(
            {
                "task": task,
                "method": method,
                "cost_vs_arm": round(spearman(cost, arm_gap), 3),
                "cost_vs_cubes": round(spearman(cost, cube_gap), 3),
                "pairs": pairs,
            }
        )
        print(rows[-1], flush=True)
    return rows


def starts(task, val, horizon, episodes):
    """``episodes`` (episode, step) pairs, with every cube resting on the table and the robot still, after which a cube
    moves more than ``THRESHOLD`` within ``horizon`` steps: only the robot can move it there."""
    generator = torch.Generator().manual_seed(horizon)
    n, t = val["qpos"].shape[:2]
    chosen = []
    while len(chosen) < episodes:
        e, s = (
            int(torch.randint(n, (1,), generator=generator)),
            int(torch.randint(t - horizon, (1,), generator=generator)),
        )
        moved = (cubes(val["qpos"][e, s + horizon], CUBES[task]) - cubes(val["qpos"][e, s], CUBES[task])).norm(dim=-1)
        resting = (cubes(val["qpos"][e, s], CUBES[task])[:, 2] < 0.03).all() and val["qvel"][e, s].abs().max() < 0.05
        if moved.max() > THRESHOLD and resting and (e, s) not in chosen:
            chosen.append((e, s))
    return chosen


class Worlds:
    """One OGBench simulator per episode, set to recorded states and stepped without episode limits or resets."""

    def __init__(self, task, count):
        import ogbench

        self.envs = [
            ogbench.make_env_and_datasets(TASKS[task][1], env_only=True, width=64, height=64).unwrapped
            for _ in range(count)
        ]
        for i, env in enumerate(self.envs):
            env.reset(seed=i)
        low, high = self.envs[0].action_space.low, self.envs[0].action_space.high
        assert np.allclose(low, -1) and np.allclose(high, 1), "actions are expected in [-1, 1]"

    def set(self, qpos, qvel):
        for env, p, v in zip(self.envs, qpos, qvel):
            env.set_state(p.numpy().astype(np.float64), v.numpy().astype(np.float64))
        return self.observe()

    def observe(self):
        frames = np.stack([env.compute_observation() for env in self.envs])
        return torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 255

    def step(self, actions):
        for env, a in zip(self.envs, actions.numpy()):
            env.step(a)
            env._reset_next_step = False
        return self.observe()

    def qpos(self):
        return torch.from_numpy(np.stack([env._data.qpos.copy() for env in self.envs])).double()


def reach(task, val, device, horizons, episodes):
    rows = []
    for horizon in horizons:
        chosen = starts(task, val, horizon, episodes)
        e, s = torch.tensor([c[0] for c in chosen]), torch.tensor([c[1] for c in chosen])
        start_q, goal_q = val["qpos"][e, s].double(), val["qpos"][e, s + horizon].double()
        goal_frames = val["observations"][e, s + horizon].float() / 255
        recorded = val["actions"][e[:, None], s[:, None] + torch.arange(horizon)]
        for method in ("replay", "random", *ENCODERS):
            worlds = Worlds(task, len(chosen))
            obs = worlds.set(val["qpos"][e, s], val["qvel"][e, s])
            generator = torch.Generator().manual_seed(0)
            if method in ENCODERS:
                model = load(task, method, device, recorded.shape[-1])
                act = policy(model, recorded.shape[-1], encode(model, goal_frames[:, None], device)[:, 0], device)
            success = torch.zeros(len(chosen), dtype=torch.bool)
            for step in range(2 * horizon):
                if method == "replay":
                    action = recorded[:, step] if step < horizon else torch.zeros_like(recorded[:, 0])
                elif method == "random":
                    action = torch.rand(recorded[:, 0].shape, generator=generator) * 2 - 1
                else:
                    action = act(obs)
                obs = worlds.step(action)
                gap = (cubes(worlds.qpos(), CUBES[task]) - cubes(goal_q, CUBES[task])).norm(dim=-1)
                success |= (gap < THRESHOLD).all(-1)
            end_q = worlds.qpos()
            arm_left = (arm(end_q) - arm(goal_q)).norm(dim=-1) / (arm(start_q) - arm(goal_q)).norm(dim=-1)
            cube_start = (cubes(start_q, CUBES[task]) - cubes(goal_q, CUBES[task])).norm(dim=-1).sum(-1)
            cube_left = (cubes(end_q, CUBES[task]) - cubes(goal_q, CUBES[task])).norm(dim=-1).sum(-1) / cube_start
            rows.append(
                {
                    "task": task,
                    "horizon": horizon,
                    "method": method,
                    "success": round(success.double().mean().item(), 4),
                    "episodes": len(chosen),
                    "arm_gap_left": round(arm_left.median().item(), 3),
                    "cube_gap_left": round(cube_left.median().item(), 3),
                }
            )
            print(rows[-1], flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tasks", nargs="+", choices=CUBES, default=list(CUBES))
    parser.add_argument("--horizons", nargs="+", type=int, default=list(HORIZONS))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    episodes, pairs, horizons = EPISODES, PAIRS, tuple(args.horizons)
    if args.smoke:
        episodes, pairs, horizons = SMOKE["episodes"], SMOKE["pairs"], SMOKE["horizons"]
    cost, reached = [], []
    for task in args.tasks:
        val = load_ogbench(TASKS[task][1], split="val", info=True)
        cost += cost_rows(task, val, device, pairs)
        reached += reach(task, val, device, horizons, episodes)
    out = ROOT / ("diagnose_smoke.json" if args.smoke else "diagnose.json")
    out.write_text(json.dumps({"cost": cost, "reach": reached}))
    if not args.smoke:
        for name, rows in (("diagnose_cost.csv", cost), ("diagnose_reach.csv", reached)):
            with (ROOT / name).open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)


if __name__ == "__main__":
    main()
