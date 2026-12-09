"""Can a JEPA world model trained on random shots play mini-golf? One cell per (hole, method, seed).

    python run.py cell --hole spiral --method sigreg --seed 0     # one cell
    python run.py grid --workers 4                                # every cell not yet done, 4 at a time
    python run.py grid --holes straight maze --smoke              # a tiny run of some holes

Methods:

- ``random``: uniformly random shots.
- ``sim_line`` and ``sim_path``: the same CEM planner with the true simulator, scoring the ball's straight-line
  distance to the cup, or its path length around rails and water. They bound what planning can do on a hole with
  perfect dynamics, and show how much a goal cost that ignores the course costs.
- ``sigreg`` and ``slow_svreg``: ``RegJEPA`` trained on random shots from random resting positions, with the
  regularizers that did best on easy and on hard goals in the regularizer comparison. CEM plans in latent space from
  the last three frames toward an image of the ball in the cup.
- ``sim_latent``: the simulator planner scoring states by the trained SIGReg model's latent distance to the goal
  image. Run after ``sigreg``, it separates the model's goal cost from its dynamics.

Each cell writes ``runs/<hole>/<method>/seed<k>/metrics.json`` (holed and shots per episode, closest approach to the
cup, and for the models the position R² of the predicted resting point), and for models ``model.pt`` and
``training.json``. Finished cells are skipped, so an interrupted grid resumes. ``aggregate.py`` makes the tables.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from torch_world import evaluation, metrics
from torch_world.datasets import TrajectoryDataset
from torch_world.envs import MiniGolf
from torch_world.envs.minigolf import DIFFICULTY
from torch_world.losses import SIGReg, SVReg
from torch_world.models import RegJEPA
from torch_world.nn import CLSEncoder
from torch_world.planning import CEM
from torch_world.utils import fit

ROOT = Path(__file__).parent
SEEDS = (0, 1, 2)
HOLES = tuple(DIFFICULTY)
BUDGET = {"easy": 4, "medium": 6, "hard": 8}
MODELS = {
    "sigreg": lambda: {"regularizer": SIGReg(), "per_frame": True, "proj_dim": 512, "lamb": 0.05},
    "slow_svreg": lambda: {"regularizer": SVReg(), "lamb": 10.0, "slow_fraction": 1 / 8, "gate": 0.1},
}
SIMULATORS = ("sim_line", "sim_path")
BASELINE = "random"
PROBE = "sim_latent"
METHODS = (BASELINE, *SIMULATORS, *MODELS, PROBE)
PLANNER = {"horizon": 2, "num_samples": 512, "num_elites": 64, "iterations": 8}
SCALE = {"episodes": 8192, "length": 9, "held_out": 512, "epochs": 5, "trials": 32}
SMOKE = {"episodes": 64, "length": 5, "held_out": 32, "epochs": 1, "trials": 4}


def make(hole, n, device):
    return MiniGolf(hole, batch_size=n, size=64, device=device, max_episode_steps=BUDGET[DIFFICULTY[hole]])


def resting_positions(env, n, generator):
    """``n`` ball states ``(n, 3)`` at rest on the course: on flat fairway or sand, clear of posts and the cup."""
    out = []
    while sum(len(o) for o in out) < n:
        xy = torch.rand(4 * n, 2, generator=generator) * torch.tensor([env.width, env.height])
        xy = xy.to(env.device)
        x, y = env._cell(xy)
        ok = ~env._solid[y, x] & ~env._water[y, x] & (env._pull[y, x].abs().sum(-1) == 0)
        ok &= (xy - env.cup).norm(dim=-1) > env.cup_radius
        if len(env.posts):
            ok &= (xy[:, None] - env.posts).norm(dim=-1).min(1).values > env.post_radius
        out.append(xy[ok])
    xy = torch.cat(out)[:n]
    return torch.cat([xy, xy.new_zeros(n, 1)], -1)


def data(hole, n, length, generator, device):
    """Random shots from random resting positions: ``pixels`` ``(n, T, 3, 64, 64)``, ``actions`` and ball ``states``."""
    env = make(hole, n, device)
    state = resting_positions(env, n, generator)
    frames, actions, states = [], [], []
    for t in range(length):
        frames.append(env.render(state).cpu())
        states.append(state.cpu())
        shot = torch.rand(n, 2, generator=generator) * 2 - 1
        if t == length - 1:
            shot = torch.zeros_like(shot)
        actions.append(shot)
        state = env.simulate(state, shot.to(device))
    return {"pixels": torch.stack(frames, 1), "actions": torch.stack(actions, 1), "states": torch.stack(states, 1)}


def build(method):
    encoder = CLSEncoder(img_size=64, patch_size=8, embed_dim=128, depth=4, num_heads=4)
    return RegJEPA(
        encoder, action_dim=2, embed_dim=128, depth=4, num_heads=4, head_dim=32, mlp_dim=512, **MODELS[method]()
    )


@torch.no_grad()
def in_context(model, held_out, device):
    """The model's prediction of every step from the ``history`` steps before it: ``(N, T - history, D)``."""
    frames, actions = held_out["pixels"].to(device), held_out["actions"].to(device)
    z = torch.cat([model.encode(f[:, None])[:, 0] for f in frames.flatten(0, 1).split(512)])
    z = z.unflatten(0, frames.shape[:2])
    h = model.history
    windows = z.unfold(1, h, 1)[:, :-1].movedim(-1, -2)
    acts = actions.unfold(1, h, 1)[:, :-1].movedim(-1, -2)
    pred = torch.cat(
        [model.predict(w, a)[:, -1] for w, a in zip(windows.flatten(0, 1).split(512), acts.flatten(0, 1).split(512))]
    )
    return pred.unflatten(0, windows.shape[:2])


class SimulatorCEM:
    """CEM over shot sequences with the true simulator, scoring the mean cost of the states after each shot."""

    def __init__(self, env, cost, generator):
        self.env, self.cost, self.generator = env, cost, generator

    def __call__(self, obs):
        env, p = self.env, PLANNER
        b, s, h = env.batch_size, p["num_samples"], p["horizon"]
        mean, std = torch.zeros(b, h, 2, device=env.device), torch.ones(b, h, 2, device=env.device)
        for _ in range(p["iterations"]):
            noise = torch.randn(b, s, h, 2, generator=self.generator).to(env.device)
            samples = (mean[:, None] + std[:, None] * noise).clamp(-1, 1)
            state, costs = env.state.repeat_interleave(s, 0), []
            for t in range(h):
                state = env.simulate(state, samples[:, :, t].flatten(0, 1))
                costs.append(self.cost(state))
            cost = torch.stack(costs).mean(0).view(b, s)
            elites = samples[torch.arange(b)[:, None], cost.topk(p["num_elites"], largest=False).indices]
            mean, std = elites.mean(1), elites.std(1)
        return mean[:, 0]


def latent_cost(model, env):
    goal = model.encode(env.render(env.goal[:1])[:, None])[:, 0]

    @torch.no_grad()
    def cost(states):
        z = torch.cat([model.encode(f[:, None])[:, 0] for f in env.render(states).split(4096)])
        return (z - goal).square().flatten(1).mean(1)

    return cost


def line_cost(env):
    return lambda states: torch.where(states[:, 2] > 0.5, 0.0, (states[:, :2] - env.cup).norm(dim=-1))


def play(hole, policy_for, device):
    """Every trial plays the hole from the tee: holed, shots taken and the closest approach as a share of the tee's."""
    env = make(hole, SCALE["trials"], device)
    start = env.state.clone()
    policy = policy_for(env)
    result = evaluation.goal_reaching(env, {"p": policy}, start, env.goal, steps=env.max_episode_steps)
    holed = result.reached["p"][:, 1:]
    shots = torch.where(holed.any(1), holed.float().argmax(1) + 1, -1)
    closest = result.distances["p"].amin(1) / result.distances["p"][:, 0]
    return {
        "holed": holed.any(1).cpu().tolist(),
        "shots": shots.cpu().tolist(),
        "closest": closest.cpu().tolist(),
        "budget": env.max_episode_steps,
    }


def run_cell(hole, method, seed, out_dir, device):
    out = out_dir / hole / method / f"seed{seed}"
    if (out / "metrics.json").exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    tic = time.time()
    torch.manual_seed(seed)
    result = {"hole": hole, "tier": DIFFICULTY[hole], "method": method, "seed": seed}
    if method == BASELINE:
        result |= play(hole, lambda env: evaluation.random_policy(env), device)
    elif method in SIMULATORS:
        generator = torch.Generator().manual_seed(seed)
        result |= play(
            hole,
            lambda env: SimulatorCEM(env, line_cost(env) if method == "sim_line" else env.distance, generator),
            device,
        )
    elif method == PROBE:
        model = build("sigreg")
        model.load_state_dict(torch.load(out_dir / hole / "sigreg" / f"seed{seed}" / "model.pt", map_location="cpu"))
        model.to(device).eval()
        generator = torch.Generator().manual_seed(seed)
        result |= play(hole, lambda env: SimulatorCEM(env, latent_cost(model, env), generator), device)
    else:
        model = build(method)
        if (out / "model.pt").exists() and (out / "training.json").exists():
            model.load_state_dict(torch.load(out / "model.pt", map_location="cpu"))
            training = json.loads((out / "training.json").read_text())
        else:
            train = data(hole, SCALE["episodes"], SCALE["length"], torch.Generator().manual_seed(0), device)
            loader = DataLoader(TrajectoryDataset(train, window=4), batch_size=128, shuffle=True, drop_last=True)
            torch.manual_seed(seed)
            log = fit(model, loader, epochs=SCALE["epochs"], clip=1.0, device=device)
            training = {"train_minutes": (time.time() - tic) / 60, "losses": {k: v[::10] for k, v in log.items()}}
            torch.save(model.state_dict(), out / "model.pt")
            (out / "training.json").write_text(json.dumps(training))
            del train, loader
        model.to(device).eval()
        held_out = data(hole, SCALE["held_out"], SCALE["length"], torch.Generator().manual_seed(2), device)
        belief = in_context(model, held_out, device).flatten(0, 1)
        states = held_out["states"][:, model.history :].flatten(0, 1).to(device)
        resting = states[:, 2] < 0.5
        belief, xy = belief[resting], states[resting, :2]
        half = len(belief) // 2
        probe = metrics.linear_probe(belief[:half], xy[:half], belief[half:], xy[half:])
        cem = CEM(action_dim=2, bounds=(-1, 1), objective="path", **PLANNER)

        def policy_for(env):
            goal = env.render(env.goal)
            return evaluation.goal_policy(model, cem, goal, context=model.history)

        result |= play(hole, policy_for, device)
        result |= {"position_r2": probe.score, "train_minutes": training["train_minutes"]}
    result |= {"planner": PLANNER, "minutes": (time.time() - tic) / 60}
    (out / "metrics.json").write_text(json.dumps(result))


def cells(holes):
    for hole in holes:
        yield hole, BASELINE, SEEDS[0]
        for method in (*SIMULATORS, *MODELS, PROBE):
            for seed in SEEDS:
                yield hole, method, seed


def run_grid(out_dir, workers, holes):
    pending = [c for c in cells(holes) if not (out_dir / c[0] / c[1] / f"seed{c[2]}" / "metrics.json").exists()]
    print(f"{len(pending)} cells to run, {workers} at a time", flush=True)
    running, failed, tic = [], [], time.time()
    while pending or running:
        while pending and len(running) < workers:
            hole, method, seed = pending.pop(0)
            log = out_dir / hole / method / f"seed{seed}" / "log.txt"
            log.parent.mkdir(parents=True, exist_ok=True)
            cmd = [sys.executable, "-u", __file__, "cell", "--hole", hole, "--method", method, "--seed", str(seed)]
            cmd += ["--out", str(out_dir)] + (["--smoke"] if SCALE is SMOKE else [])
            handle = log.open("w")
            running.append(
                ((hole, method, seed), subprocess.Popen(cmd, stdout=handle, stderr=subprocess.STDOUT), handle)
            )
        time.sleep(5)
        for cell, proc, handle in list(running):
            if proc.poll() is not None:
                running.remove((cell, proc, handle))
                handle.close()
                if proc.returncode:
                    failed.append(cell)
                status = "done" if proc.returncode == 0 else f"FAILED ({proc.returncode})"
                print(f"{(time.time() - tic) / 60:6.1f} min  {'/'.join(map(str, cell))}  {status}", flush=True)
    print(f"finished in {(time.time() - tic) / 60:.1f} min, {len(failed)} failed: {failed}", flush=True)
    return int(bool(failed))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("cell", "grid"))
    parser.add_argument("--hole", choices=HOLES)
    parser.add_argument("--holes", nargs="+", choices=HOLES, default=list(HOLES), help="grid: these holes only")
    parser.add_argument("--method", choices=METHODS)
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
        run_cell(args.hole, args.method, args.seed, args.out, device)
    else:
        sys.exit(run_grid(args.out, args.workers, args.holes))


if __name__ == "__main__":
    main()
