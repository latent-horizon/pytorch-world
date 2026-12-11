"""Is the model or the search at fault? Plans toward goals 25 steps away, scored by the model and by the simulator.

    python search.py                          # cube-single, every encoder and budget
    python search.py --smoke

For the reachable cube-single goals of ``diagnose.py`` (horizon 25: five chunks of five actions), it writes
``search.csv`` with, per encoder and CEM budget:

- ``model_true`` and ``model_plan``: the model's final-latent cost of the recorded actions and of the planned ones;
  ``plan_beats_true`` is the share of goals where the plan scores lower.
- ``real_true`` and ``real_plan``: the same cost measured on the frames the simulator actually reaches, which separates
  a cost blind to the cube (``real_plan`` close to ``real_true``) from a model the plan exploits (``real_plan`` far
  above ``model_plan``).
- ``sim_success``: the share of goals reached when the plan runs open loop in the simulator, with the cube within 4 cm.
- ``true_success``: the same for the recorded actions, which checks the setup.
"""

import argparse
import csv
from pathlib import Path

import torch
from diagnose import CUBES, THRESHOLD, Worlds, cubes, load, starts
from run import ENCODERS, FRAMESKIP, TASKS, HeldActions, encode

from torch_world.datasets import load_ogbench
from torch_world.planning import CEM

ROOT = Path(__file__).parent
TASK, HORIZON, EPISODES, GOALS_PER_PLAN = "cube-single", 25, 32, 4
BUDGETS = {
    "run.py": (128, 16, 5, False, 1.0),
    "medium": (512, 64, 20, False, 1.0),
    "held": (128, 16, 5, True, 0.5),
    "held-medium": (512, 64, 20, True, 0.5),
}
SMOKE = {"episodes": 2, "budgets": {"run.py": (16, 4, 2, False, 1.0), "held": (16, 4, 2, True, 0.5)}}


def execute(world_states, actions, goal_q):
    worlds = Worlds(TASK, len(actions))
    worlds.set(*world_states)
    for step in range(actions.shape[1]):
        frames = worlds.step(actions[:, step])
    gap = (cubes(worlds.qpos(), CUBES[TASK]) - cubes(goal_q, CUBES[TASK])).norm(dim=-1)
    return (gap < THRESHOLD).all(-1), frames


@torch.no_grad()
def final_cost(model, z0, chunks, goal, device):
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        rollout = model.rollout(z0, chunks.to(device)).float()
    return (rollout[:, -1] - goal).square().flatten(1).mean(1).cpu()


@torch.no_grad()
def latent_cost(model, frames, goal, device):
    return (encode(model, frames[:, None], device)[:, 0] - goal).square().flatten(1).mean(1).cpu()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    episodes, budgets = (SMOKE["episodes"], SMOKE["budgets"]) if args.smoke else (EPISODES, BUDGETS)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    val = load_ogbench(TASKS[TASK][1], split="val", info=True)
    chosen = starts(TASK, val, HORIZON, episodes)
    e, s = torch.tensor([c[0] for c in chosen]), torch.tensor([c[1] for c in chosen])
    states = (val["qpos"][e, s], val["qvel"][e, s])
    goal_q = val["qpos"][e, s + HORIZON].double()
    recorded = val["actions"][e[:, None], s[:, None] + torch.arange(HORIZON)].float()
    true_chunks = recorded.reshape(len(chosen), HORIZON // FRAMESKIP, -1)
    true_success, true_frames = execute(states, recorded, goal_q)
    rows = []
    for method in ENCODERS:
        model = load(TASK, method, device, recorded.shape[-1])
        z0 = encode(model, val["observations"][e, s][:, None], device)
        goal = encode(model, val["observations"][e, s + HORIZON][:, None], device)[:, 0]
        model_true = final_cost(model, z0, true_chunks, goal, device)
        real_true = latent_cost(model, true_frames, goal, device)
        for name, (samples, elites, iterations, held, std) in budgets.items():
            cem = CEM(
                horizon=HORIZON // FRAMESKIP,
                action_dim=recorded.shape[-1] if held else true_chunks.shape[-1],
                std=std,
                num_samples=samples,
                num_elites=elites,
                iterations=iterations,
                bounds=(-1, 1),
            )
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                generator = torch.Generator(device).manual_seed(0)
                plan = torch.cat(
                    [
                        cem(HeldActions(model) if held else model, z, g, generator=generator).float().cpu()
                        for z, g in zip(z0.split(GOALS_PER_PLAN), goal.split(GOALS_PER_PLAN))
                    ]
                )
            if held:
                plan = plan.repeat(1, 1, FRAMESKIP)
            model_plan = final_cost(model, z0, plan, goal, device)
            reached, frames = execute(states, plan.reshape(len(chosen), HORIZON, -1), goal_q)
            real_plan = latent_cost(model, frames, goal, device)
            rows.append(
                {
                    "method": method,
                    "budget": name,
                    "samples": samples,
                    "iterations": iterations,
                    "held": held,
                    "std": std,
                    "model_true": round(model_true.mean().item(), 4),
                    "model_plan": round(model_plan.mean().item(), 4),
                    "plan_beats_true": round((model_plan < model_true).double().mean().item(), 3),
                    "real_true": round(real_true.mean().item(), 4),
                    "real_plan": round(real_plan.mean().item(), 4),
                    "sim_success": round(reached.double().mean().item(), 3),
                    "true_success": round(true_success.double().mean().item(), 3),
                    "episodes": len(chosen),
                }
            )
            print(rows[-1], flush=True)
    if not args.smoke:
        with (ROOT / "search.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
