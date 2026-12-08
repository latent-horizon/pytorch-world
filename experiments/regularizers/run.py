"""Train and evaluate one world model per (task, regularizer, seed) cell of the regularizer comparison.

    python run.py cell --task umaze --reg slow_svreg --seed 0     # one cell
    python run.py grid --workers 4                               # every cell not yet done, 4 at a time
    python run.py grid --tasks maze_top ice_top                  # the cells of some tasks only

Each cell writes to ``runs/<task>/<reg>/seed<k>/``: ``model.pt`` and ``training.json`` (losses, minutes),
``metrics.json`` (planning success per episode, distance fidelity, position R², effective dimension) and, for the
first seed, ``latents.pt`` for the latent-map figure. A cell whose ``metrics.json`` exists is skipped, so an
interrupted grid resumes; a cell with a trained model and no ``metrics.json`` is only evaluated again.

The model plans and is probed from context: the planner starts from the last ``history`` frames and the actions
between them, probes read the model's prediction of a step from the steps before it, and a goal is reached in any
heading (the cost is to the nearest of the goal's views).
``aggregate.py`` turns the runs into tables and figures.
"""

import argparse
import heapq
import json
import subprocess
import sys
import time
from pathlib import Path

import torch
from puzzles import puzzle_tasks
from torch.utils.data import DataLoader

from torch_world import evaluation, metrics, plots
from torch_world.datasets import TrajectoryDataset
from torch_world.envs import PointMaze, TwoRooms
from torch_world.losses import SIGReg, SVReg, VICReg
from torch_world.models import RegJEPA
from torch_world.nn import CLSEncoder
from torch_world.planning import CEM
from torch_world.utils import fit

ROOT = Path(__file__).parent
SEEDS = (0, 1, 2)
LEVELS = ("easy", "hard")

REGULARIZERS = {
    "sigreg": ("SIGReg", lambda: {"regularizer": SIGReg(), "per_frame": True, "proj_dim": 512, "lamb": 0.05}),
    "vicreg": ("VICReg", lambda: {"regularizer": VICReg(), "lamb": 10.0}),
    "svreg": ("SVReg", lambda: {"regularizer": SVReg(), "lamb": 10.0}),
    "slow_svreg": (
        "Slow SVReg",
        lambda: {"regularizer": SVReg(), "lamb": 10.0, "slow_fraction": 1 / 8, "gate": 0.1},
    ),
}
BASELINE = "random"
SCALE = {"episodes": 1024, "held_out": 256, "epochs": 5, "tasks": 32, "steps": None, "probe": 2000, "map": 1500}
SMOKE = {"episodes": 32, "held_out": 16, "epochs": 1, "tasks": 4, "steps": 3, "probe": 64, "map": 64}


def door_path(env, a, b):
    door = torch.stack([torch.full((33,), 0.5), torch.linspace(0.42, 0.58, 33)], -1).to(a)
    through = ((a[:, None] - door).norm(dim=-1) + (door - b[:, None]).norm(dim=-1)).min(1).values
    return torch.where(env.room(a) == env.room(b), (a - b).norm(dim=-1), through)


def maze_path(env, a, b):
    return env.cells(a, b) + (a - b).norm(dim=-1) / 10


def build(reg):
    encoder = CLSEncoder(img_size=64, patch_size=8, embed_dim=128, depth=4, num_heads=4)
    kwargs = REGULARIZERS[reg][1]()
    return RegJEPA(encoder, action_dim=2, embed_dim=128, depth=4, num_heads=4, head_dim=32, mlp_dim=512, **kwargs)


def ranks(x):
    x = torch.as_tensor(x, dtype=torch.float64)
    return (x[:, None] > x[None]).sum(1) + ((x[:, None] == x[None]).sum(1) - 1) / 2


def spearman(x, y):
    return torch.corrcoef(torch.stack([ranks(x), ranks(y)]))[0, 1].item()


@torch.no_grad()
def encode(model, frames):
    return torch.cat([model.encode(frames[i : i + 512, None])[:, 0] for i in range(0, len(frames), 512)])


def geodesic_from(env, start, points, res=96):
    """Shortest-path length from ``start`` (2,) to each of ``points`` (N, 2) through free space, on a grid."""
    centers = (torch.stack(torch.meshgrid(torch.arange(res), torch.arange(res), indexing="xy"), -1) + 0.5) / res
    margin, env.margin = env.margin, 0.0
    free = (~env.blocked(centers.reshape(-1, 2).to(start))).reshape(res, res).cpu()
    env.margin = margin
    dist = torch.full((res, res), float("inf"))
    sr, sc = (start.cpu() * res).long().clamp(0, res - 1).flip(0).tolist()
    dist[sr, sc], heap = 0.0, [(0.0, sr, sc)]
    steps = [(dr, dc, (dr * dr + dc * dc) ** 0.5 / res) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if dr or dc]
    while heap:
        d, r, c = heapq.heappop(heap)
        if d > dist[r, c]:
            continue
        for dr, dc, w in steps:
            r1, c1 = r + dr, c + dc
            inside = 0 <= r1 < res and 0 <= c1 < res
            if inside and free[r1, c1] and free[r, c1] and free[r1, c] and d + w < dist[r1, c1]:
                dist[r1, c1] = d + w
                heapq.heappush(heap, (d + w, r1, c1))
    idx = (points.cpu() * res).long().clamp(0, res - 1)
    return dist[idx[:, 1], idx[:, 0]]


class PointTask:
    """A continuous point task: the point mazes and Two-Rooms, with the interface every task of the grid shares."""

    def __init__(self, name, make, levels, steps, path):
        self.name, self._make, self.levels, self._path = name, make, levels, path
        self.steps = {level: steps for level in LEVELS}

    def make(self, n, device):
        return self._make(n, device)

    def data(self, n, steps, generator, device):
        return self.make(n, device).collect(steps, generator=generator)

    def identity(self, data):
        return data["states"]

    def targets(self, env, n, generator):
        return env.free(n, generator=generator)

    def states_of(self, points):
        return points

    def path(self, env, a, b):
        return self._path(env, a.to(env.device), b.to(env.device)).cpu()

    def goal_frames(self, env, states):
        return env.render(states)[:, None]

    def map_points(self, env):
        points = env.free(SCALE["map"], generator=torch.Generator().manual_seed(6))
        return points, points.cpu(), geodesic_from(env, points[(points[:, 0] + points[:, 1]).argmin()], points)

    def goals(self, env, level, n, generator):
        return env.tasks(generator, **self.levels[level])

    def background(self):
        return self.make(1, "cpu").render(torch.full((1, 2), -1.0))[0]


TASKS = {
    "umaze": PointTask(
        "U-maze",
        lambda n, device: PointMaze("umaze", batch_size=n, device=device),
        {"easy": {"min_cells": 1, "max_cells": 2}, "hard": {"min_cells": 5}},
        60,
        maze_path,
    ),
    "medium": PointTask(
        "Medium",
        lambda n, device: PointMaze("medium", batch_size=n, device=device),
        {"easy": {"min_cells": 1, "max_cells": 2}, "hard": {"min_cells": 7}},
        100,
        maze_path,
    ),
    "two_rooms": PointTask(
        "Two-Rooms",
        lambda n, device: TwoRooms(batch_size=n, device=device),
        {"easy": {"same_room": True}, "hard": {"same_room": False}},
        60,
        door_path,
    ),
    **puzzle_tasks(),
}


class AnyGoal:
    """``model`` whose cost to a set of goal latents ``(B, K, ...)`` is the cost to the nearest of them."""

    def __init__(self, model):
        self.model, self.history = model, model.history

    def parameters(self):
        return self.model.parameters()

    def encode(self, pixels):
        return self.model.encode(pixels)

    def rollout(self, z, actions):
        return self.model.rollout(z, actions)

    def cost(self, z, goals):
        return torch.stack([self.model.cost(z, goals[:, k]) for k in range(goals.size(1))]).amin(0)


@torch.no_grad()
def in_context(model, data, device):
    """The model's prediction of every step from the ``history`` steps before it: ``(N, T - history, D)``."""
    frames, actions = data["pixels"].to(device), data["actions"].to(device)
    z = encode(model, frames.flatten(0, 1)).unflatten(0, frames.shape[:2])
    h = model.history
    windows = z.unfold(1, h, 1)[:, :-1].movedim(-1, -2)
    acts = actions.unfold(1, h, 1)[:, :-1].movedim(-1, -2)
    pred = torch.cat(
        [model.predict(w, a)[:, -1] for w, a in zip(windows.flatten(0, 1).split(512), acts.flatten(0, 1).split(512))]
    )
    return z, pred.unflatten(0, windows.shape[:2])


def plan(task, policy_for, device):
    """Success per episode ``{level: [bool] * 32}`` of closed-loop planning from fixed starts and goals."""
    spec, out = TASKS[task], {}
    env = spec.make(SCALE["tasks"], device)
    for level in LEVELS:
        start, goal = spec.goals(env, level, SCALE["tasks"], torch.Generator().manual_seed(1))
        start, goal = start.to(device), goal.to(device)
        policy = policy_for(env, spec.goal_frames(env, goal))
        result = evaluation.goal_reaching(
            env, {"p": policy}, start, goal, steps=SCALE["steps"] or spec.steps[level], success="reached"
        )
        out[level] = result.success["p"].cpu().tolist()
    return out


def run_cell(task, reg, seed, out_dir, device):
    out = out_dir / task / reg / f"seed{seed}"
    if (out / "metrics.json").exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    tic = time.time()
    spec = TASKS[task]
    torch.manual_seed(seed)
    if reg == BASELINE:
        success = plan(task, lambda env, goals: evaluation.random_policy(env), device)
        (out / "metrics.json").write_text(json.dumps({"task": task, "reg": reg, "seed": seed, "success": success}))
        return

    held_out = spec.data(SCALE["held_out"], 17, torch.Generator().manual_seed(2), device)
    model = build(reg)
    if (out / "model.pt").exists() and (out / "training.json").exists():
        model.load_state_dict(torch.load(out / "model.pt", map_location="cpu"))
        model.to(device).eval()
        training = json.loads((out / "training.json").read_text())
    else:
        data = spec.data(SCALE["episodes"], 65, torch.Generator().manual_seed(0), device)
        loader = DataLoader(TrajectoryDataset(data, window=4), batch_size=128, shuffle=True, drop_last=True)
        torch.manual_seed(seed)
        log = fit(model, loader, epochs=SCALE["epochs"], clip=1.0, device=device)
        training = {"train_minutes": (time.time() - tic) / 60, "losses": {k: v[::10] for k, v in log.items()}}
        torch.save(model.state_dict(), out / "model.pt")
        (out / "training.json").write_text(json.dumps(training))

    env = spec.make(1, device)
    z, belief = in_context(model, held_out, device)
    h = model.history
    where, states = spec.identity(held_out)[:, h:], held_out["states"][:, h:].to(device)
    half = len(belief) // 2
    probe = metrics.linear_probe(
        belief[:half].flatten(0, 1),
        states[:half].flatten(0, 1),
        belief[half:].flatten(0, 1),
        states[half:].flatten(0, 1),
    )
    g = torch.Generator().manual_seed(5)
    pick = torch.randint(belief.shape[0] * belief.shape[1], (SCALE["probe"],), generator=g)
    targets = spec.targets(env, SCALE["probe"], g)
    path = spec.path(env, where.flatten(0, 1)[pick], targets)
    goals = spec.goal_frames(env, spec.states_of(targets).to(device))
    with torch.no_grad():
        goal_latents = model.encode(goals.flatten(0, 1)[:, None])[:, 0].unflatten(0, goals.shape[:2])
        cost = AnyGoal(model).cost(belief.flatten(0, 1)[pick.to(device)][:, None], goal_latents).cpu()
    reachable = path >= 0

    if seed == SEEDS[0]:
        states, points, color = spec.map_points(env)
        latents = encode(model, env.render(states.to(device))).cpu()
        torch.save({"points": points.cpu(), "color": color.cpu(), "latents": latents.half()}, out / "latents.pt")

    cem = CEM(horizon=8, action_dim=2, num_samples=128, num_elites=16, iterations=5, bounds=(-1, 1), objective="path")
    success = plan(
        task, lambda env, goals: evaluation.goal_policy(AnyGoal(model), cem, goals, context=model.history), device
    )
    result = {
        "task": task,
        "reg": reg,
        "seed": seed,
        "success": success,
        "distance_rho": spearman(cost[reachable], path[reachable]),
        "position_r2": probe.score,
        "eff_dim": plots.participation_ratio(z.flatten(0, 1)),
        "train_minutes": training["train_minutes"],
        "eval_minutes": (time.time() - tic) / 60,
        "losses": training["losses"],
    }
    (out / "metrics.json").write_text(json.dumps(result))


def cells(tasks):
    for task in tasks:
        yield task, BASELINE, SEEDS[0]
        for reg in REGULARIZERS:
            for seed in SEEDS:
                yield task, reg, seed


def run_grid(out_dir, workers, tasks):
    pending = [c for c in cells(tasks) if not (out_dir / c[0] / c[1] / f"seed{c[2]}" / "metrics.json").exists()]
    print(f"{len(pending)} cells to run, {workers} at a time", flush=True)
    running, failed, tic = [], [], time.time()
    while pending or running:
        while pending and len(running) < workers:
            task, reg, seed = pending.pop(0)
            log = out_dir / task / reg / f"seed{seed}" / "log.txt"
            log.parent.mkdir(parents=True, exist_ok=True)
            cmd = [sys.executable, "-u", __file__, "cell", "--task", task, "--reg", reg, "--seed", str(seed)]
            cmd += ["--out", str(out_dir)] + (["--smoke"] if SCALE is SMOKE else [])
            handle = log.open("w")
            proc = subprocess.Popen(cmd, stdout=handle, stderr=subprocess.STDOUT)
            running.append(((task, reg, seed), proc, handle))
        time.sleep(5)
        for cell, proc, handle in list(running):
            if proc.poll() is not None:
                running.remove((cell, proc, handle))
                handle.close()
                status = "done" if proc.returncode == 0 else f"FAILED ({proc.returncode})"
                if proc.returncode:
                    failed.append(cell)
                print(f"{(time.time() - tic) / 60:6.1f} min  {'/'.join(map(str, cell))}  {status}", flush=True)
    print(f"finished in {(time.time() - tic) / 60:.1f} min, {len(failed)} failed: {failed}", flush=True)
    return int(bool(failed))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("cell", "grid"))
    parser.add_argument("--task", choices=list(TASKS))
    parser.add_argument("--tasks", nargs="+", choices=list(TASKS), default=list(TASKS), help="grid: these tasks only")
    parser.add_argument("--reg", choices=[*REGULARIZERS, BASELINE])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=None, help="runs/ (runs/smoke/ with --smoke) by default")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--smoke", action="store_true", help="a tiny run that checks the pipeline in seconds")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.smoke:
        global SCALE
        SCALE = SMOKE
    if args.out is None:
        args.out = ROOT / "runs" / "smoke" if args.smoke else ROOT / "runs"
    if args.mode == "cell":
        run_cell(args.task, args.reg, args.seed, args.out, device)
    else:
        sys.exit(run_grid(args.out, args.workers, args.tasks))


if __name__ == "__main__":
    main()
