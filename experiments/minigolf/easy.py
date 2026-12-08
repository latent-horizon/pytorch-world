"""Why do the models lose the easy holes, and what wins them back? Replays the trained models under planner variants.

    python easy.py --methods sigreg slow_svreg
    python easy.py --holes all --variants "as run" "horizon 1" --out horizon.csv
    python easy.py --holes all --variants "discount 0.5" ensemble "ensemble, pessimistic" --out fixes.csv

Every variant changes one thing from the main run and keeps the trained models: a budget of 8 shots (the hard holes'),
a planning horizon of 1 or 3 shots, CEM scoring only the last predicted state, four times as many samples, the second
imagined shot weighted by half, or planning with the three seeds of a hole together. Each shot is also classed by what
the ball did: a lip-out crosses the cup faster than the capture speed and rolls on.

Writes ``easy.csv``: one row per (hole, method, seed, variant) with the success rate, lip-outs per trial, and the share
of misses whose last shot ran past the cup (overshoot) rather than stopping short of it.
"""

import argparse
import csv
from pathlib import Path

import torch
from run import BUDGET, HOLES, MODELS, PLANNER, SCALE, SEEDS, build

from torch_world import evaluation
from torch_world.envs import MiniGolf
from torch_world.envs.minigolf import DIFFICULTY
from torch_world.planning import CEM

ROOT = Path(__file__).parent
EASY = tuple(hole for hole, tier in DIFFICULTY.items() if tier == "easy")
VARIANTS = {
    "as run": {},
    "8 shots": {"budget": 8},
    "horizon 1": {"planner": {"horizon": 1}},
    "horizon 3": {"planner": {"horizon": 3}},
    "final cost": {"objective": "final"},
    "4x samples": {"planner": {"num_samples": 2048, "num_elites": 256}},
    "discount 0.5": {"objective": "final", "weights": (1.0, 0.5)},
    "ensemble": {"ensemble": 0.0},
    "ensemble, pessimistic": {"ensemble": 1.0},
    "ensemble, horizon 1": {"ensemble": 0.0, "planner": {"horizon": 1}},
}


class Discounted:
    """``model`` whose cost is a weighted mean of the goal cost of the last ``len(weights)`` imagined latents."""

    def __init__(self, model, weights):
        self.model, self.history, self.weights = model, model.history, weights

    def __getattr__(self, name):
        return getattr(self.model, name)

    def cost(self, z, goal):
        w = torch.tensor(self.weights, device=z.device)
        d = (z[:, -len(w) :] - goal[:, None]).square().flatten(2).mean(2)
        return (d * w).sum(1) / w.sum()


class Ensemble:
    """Several models of one hole planning together, each in its own latent space, concatenated on the last dim.

    A plan's cost is each member's goal cost divided by that member's cost of the first context latent, so members
    with different latent scales count alike, averaged over members, plus ``pessimism`` times their spread.
    """

    def __init__(self, models, pessimism):
        self.models, self.pessimism, self.history = models, pessimism, models[0].history

    def parameters(self):
        return self.models[0].parameters()

    def split(self, z):
        return z.chunk(len(self.models), -1)

    def encode(self, pixels):
        return torch.cat([m.encode(pixels) for m in self.models], -1)

    def rollout(self, z, actions, **cond):
        return torch.cat([m.rollout(p, actions, **cond) for m, p in zip(self.models, self.split(z))], -1)

    def cost(self, z, goal):
        d = torch.stack(
            [
                m.cost(p, g) / m.cost(p[:, :1], g).clamp_min(1e-6)
                for m, p, g in zip(self.models, self.split(z), self.split(goal))
            ]
        )
        return d.mean(0) + self.pessimism * d.std(0)


def planner_model(models, seed, variant):
    if "ensemble" in variant:
        return Ensemble(models, variant["ensemble"])
    if "weights" in variant:
        return Discounted(models[seed], variant["weights"])
    return models[seed]


class Watcher:
    """Wraps a policy and classes every shot it plays by simulating the ball's roll from the current state."""

    def __init__(self, env, policy):
        self.env, self.policy = env, policy
        self.lipouts = torch.zeros(env.batch_size, device=env.device)
        self.past = torch.zeros(env.batch_size, dtype=torch.bool, device=env.device)

    def __call__(self, obs):
        shot = self.policy(obs)
        env, start = self.env, self.env.state
        playing = start[:, 2] < 0.5
        end, path = env.simulate(start, shot, path=True)
        near = (path - env.cup).norm(dim=-1) < env.cup_radius
        self.lipouts += (near.any(0) & (end[:, 2] < 0.5) & playing).float()
        before, after = start[:, :2] - env.cup, end[:, :2] - env.cup
        self.past = torch.where(playing, (before * after).sum(-1) < 0, self.past)
        return shot


def evaluate(model, hole, variant, device):
    budget = variant.get("budget", BUDGET[DIFFICULTY[hole]])
    env = MiniGolf(hole, batch_size=SCALE["trials"], size=64, device=device, max_episode_steps=budget)
    start = env.state.clone()
    planner = PLANNER | variant.get("planner", {})
    cem = CEM(action_dim=2, bounds=(-1, 1), objective=variant.get("objective", "path"), **planner)
    watcher = Watcher(env, evaluation.goal_policy(model, cem, env.render(env.goal), context=model.history))
    result = evaluation.goal_reaching(env, {"p": watcher}, start, env.goal, steps=budget)
    holed = result.reached["p"][:, 1:].any(1)
    missed = ~holed
    return {
        "holed": round(holed.float().mean().item(), 4),
        "lipouts_per_trial": round(watcher.lipouts.mean().item(), 4),
        "overshoot_share": round(watcher.past[missed].float().mean().item(), 4) if missed.any() else "",
        "trials": len(holed),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--methods", nargs="+", choices=list(MODELS), default=list(MODELS))
    parser.add_argument("--holes", nargs="+", choices=(*HOLES, "all"), default=list(EASY), help="easy holes by default")
    parser.add_argument("--variants", nargs="+", choices=list(VARIANTS), default=list(VARIANTS))
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument("--out", type=Path, default=ROOT / "easy.csv")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows, holes = [], HOLES if args.holes == ["all"] else args.holes
    for hole in holes:
        for method in args.methods:
            models = []
            for seed in SEEDS:
                model = build(method)
                weights = args.runs / hole / method / f"seed{seed}" / "model.pt"
                model.load_state_dict(torch.load(weights, map_location="cpu"))
                models.append(model.to(device).eval())
            for seed in SEEDS:
                for name in args.variants:
                    torch.manual_seed(seed)
                    row = {"hole": hole, "method": method, "seed": seed, "variant": name}
                    model = planner_model(models, seed, VARIANTS[name])
                    rows.append(row | evaluate(model, hole, VARIANTS[name], device))
                    print(rows[-1], flush=True)
    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
