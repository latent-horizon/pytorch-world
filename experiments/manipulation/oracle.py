"""How far OGBench's own goals are, and whether the goal cost sees them: solve them with OGBench's scripted oracle.

    python oracle.py                                   # cube-single and cube-double
    python oracle.py --tasks cube-single --smoke

For each of OGBench's five evaluation goals, ``EPISODES`` episodes: OGBench's scripted cube oracle (the policy that
collected the play data) solves the goal, moving one cube at a time, lowest goal first, and its frames are kept. It
writes ``oracle_cost.csv``, one row per task and encoder, over the solved episodes:

- ``steps``: how many steps the oracle needs (median);
- ``spearman``: rank correlation of the goal cost with the oracle's remaining steps, 1 when the cost falls steadily;
- ``rises``: the share of oracle steps after which the goal cost is higher 25 steps later, although the oracle
  progressed; a planner looking 25 steps ahead prefers not to take them;
- ``peak``: the highest goal cost along the oracle's path as a share of the first frame's;
- ``solved_cost``: the cost of the oracle's last frame, which shows the goal solved, as a share of the cost of the
  first frame: near 0 when the cost recognises the solved goal, near 1 when it barely does.

The goal cost is that of the ``RoboJEPA`` models of ``run.py``. ``compare.py`` plans toward the oracle's frames
``STRIDE`` steps apart.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from diagnose import load, spearman
from run import ENCODERS, TASKS, encode

ROOT = Path(__file__).parent
CUBE_TASKS = ("cube-single", "cube-double")
EPISODES, STRIDE, LOOKAHEAD, MAX_STEPS = 4, 25, 25, 1500
SMOKE = {"episodes": 1, "task_ids": (1,), "max_steps": 300}


class CubeSolver:
    """OGBench's cube oracle in an evaluation episode: it targets one unplaced cube at a time, lowest goal first, and
    moves to the next once the cube is placed and the gripper has let go above it."""

    def __init__(self, env, seed):
        from ogbench.manipspace.oracles.markov.cube_markov import CubeMarkovOracle

        np.random.seed(seed)
        self.env = env.unwrapped
        self.oracle = CubeMarkovOracle(env=env, min_norm=0.4)
        self.mocap = self.env._cube_target_mocap_ids
        self.order = sorted(range(len(self.mocap)), key=lambda i: self.env._data.mocap_pos[self.mocap[i]][2])
        self.target = None

    def __call__(self, info):
        placed = self.env._compute_successes()
        let_go = info["proprio/gripper_contact"] < 0.1 and info["proprio/effector_pos"][2] > 0.16
        if self.target is None or (placed[self.target] and let_go):
            pending = [i for i in self.order if not placed[i]] or [self.target]
            if pending[0] != self.target:
                self.target = pending[0]
                self.oracle.reset(None, info)
        info = {
            **info,
            "privileged/target_block": self.target,
            "privileged/target_block_pos": self.env._data.mocap_pos[self.mocap[self.target]].copy(),
            "privileged/target_block_yaw": np.zeros(1),
        }
        return self.oracle.select_action(None, info)


def make(task, task_id, seed):
    import ogbench

    env = ogbench.make_env_and_datasets(TASKS[task][1], env_only=True, width=64, height=64)
    ob, info = env.reset(seed=seed, options={"task_id": task_id, "render_goal": True})
    return env, ob, info


def step(env, action):
    ob, _, _, _, info = env.unwrapped.step(np.asarray(action, dtype=np.float64))
    env.unwrapped._reset_next_step = False
    return ob, info


def images(frames):
    return torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).contiguous()


def solve(task, task_ids, episodes, max_steps):
    """Oracle episodes ``{"seed", "task_id", "goal" (3, H, W), "frames" (T + 1, 3, H, W), "qpos" (T + 1, Q),
    "solved"}``, frames in uint8."""
    runs = []
    for task_id in task_ids:
        for episode in range(episodes):
            seed = 1000 * task_id + episode
            env, ob, info = make(task, task_id, seed)
            goal, solver, frames, qpos = info["goal"], CubeSolver(env, seed), [ob], [env.unwrapped._data.qpos.copy()]
            for _ in range(max_steps):
                ob, info = step(env, solver(info))
                frames.append(ob)
                qpos.append(env.unwrapped._data.qpos.copy())
                if env.unwrapped._success:
                    break
            runs.append(
                {
                    "seed": seed,
                    "task_id": task_id,
                    "goal": images([goal])[0],
                    "frames": images(frames),
                    "qpos": torch.from_numpy(np.stack(qpos)),
                    "solved": bool(env.unwrapped._success),
                }
            )
            print(task, task_id, episode, "oracle steps", len(frames) - 1, "solved", runs[-1]["solved"], flush=True)
            env.close()
    return runs


@torch.no_grad()
def latents(model, frames, device):
    return torch.cat([encode(model, chunk[:, None], device)[:, 0] for chunk in frames.split(256)])


def cost(z, goal):
    return (z - goal).abs().flatten(1).mean(1).double().cpu()


@torch.no_grad()
def cost_rows(task, runs, device, action_dim):
    rows = []
    solved = [r for r in runs if r["solved"]]
    for method in ENCODERS:
        model = load(task, method, device, action_dim)
        rho, rises, peak, ratio = [], [], [], []
        for run in solved:
            c = cost(latents(model, run["frames"], device), latents(model, run["goal"][None], device))
            left = torch.arange(len(c) - 1, -1, -1).double()
            rho.append(spearman(c, left))
            rises.append((c[LOOKAHEAD:] > c[:-LOOKAHEAD]).double().mean().item())
            peak.append((c.max() / c[0]).item())
            ratio.append((c[-1] / c[0]).item())
        rows.append(
            {
                "task": task,
                "method": method,
                "episodes": len(runs),
                "solved": len(solved),
                "steps": int(np.median([len(r["frames"]) - 1 for r in solved])),
                "spearman": round(float(np.median(rho)), 3),
                "rises": round(float(np.median(rises)), 3),
                "peak": round(float(np.median(peak)), 3),
                "solved_cost": round(float(np.median(ratio)), 3),
            }
        )
        print(rows[-1], flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tasks", nargs="+", choices=CUBE_TASKS, default=list(CUBE_TASKS))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    episodes, task_ids, max_steps = EPISODES, range(1, 6), MAX_STEPS
    if args.smoke:
        episodes, task_ids, max_steps = SMOKE["episodes"], SMOKE["task_ids"], SMOKE["max_steps"]
    costs = []
    for task in args.tasks:
        costs += cost_rows(task, solve(task, task_ids, episodes, max_steps), device, 5)
    if not args.smoke:
        with (ROOT / "oracle_cost.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(costs[0]))
            writer.writeheader()
            writer.writerows(costs)


if __name__ == "__main__":
    main()
