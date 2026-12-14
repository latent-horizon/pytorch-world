import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from experiments.manipulation.control import GOAL_HORIZON, visual_input
from experiments.manipulation.released import load_policy
from experiments.manipulation.run import digest
from torch_world.planning import LeWAMHorizonPlanner

SEEDS = (42, 0, 1)
MODES = ("reactive", "best_of_32", "gradient")
CASES = 50
OFFSET = 25
BUDGET = 50


def sample_rows(lengths, offsets, seed):
    counts = np.maximum(np.asarray(lengths, dtype=np.int64) - OFFSET, 0)
    ends = counts.cumsum()
    if not len(ends) or ends[-1] <= CASES:
        raise ValueError("Expected at least 51 eligible Push-T windows")
    ranks = np.sort(np.random.default_rng(seed).choice(ends[-1] - 1, CASES, replace=False))
    episodes = np.searchsorted(ends, ranks, side="right")
    indices = np.asarray(offsets, dtype=np.int64)[episodes] + ranks - (ends - counts)[episodes]
    return episodes, indices


def draw(data, seed):
    episodes, indices = sample_rows(data["ep_len"][:].reshape(-1), data["ep_offset"][:].reshape(-1), seed)
    return {
        "episode": episodes,
        "index": indices,
        "state": data["state"][indices],
        "goal_state": data["state"][indices + OFFSET],
        "start": data["pixels"][indices],
        "goal": data["pixels"][indices + OFFSET],
    }


@torch.no_grad()
def evaluate(envs, model, batch, seed, mode):
    device = next(model.parameters()).device
    generator = torch.Generator(device=device).manual_seed(seed)
    planner = LeWAMHorizonPlanner(
        num_samples=32,
        horizon=GOAL_HORIZON,
        noise_horizon=OFFSET // model.frameskip,
        refinement_steps=5 if mode == "gradient" else 0,
    )

    def encode(images):
        pixels = torch.from_numpy(images).permute(0, 3, 1, 2).to(device)
        return model.encode(visual_input(pixels[:, None]))[:, 0]

    for i, env in enumerate(envs):
        env.reset(seed=seed + i)
        env._set_state(batch["state"][i])
        env._set_goal_state(batch["goal_state"][i])
    goals = encode(batch["goal"])
    current = encode(batch["start"])
    previous = torch.zeros_like(current)
    active = np.arange(len(envs))
    steps = np.zeros(len(envs), dtype=int)
    success = np.zeros(len(envs), dtype=bool)
    for t in range(0, BUDGET, model.frameskip):
        left = current.new_full((len(active),), max(1, (OFFSET - t) // model.frameskip))
        history = torch.stack([previous, current], dim=1)
        pad = torch.zeros(len(active), 2, device=device, dtype=torch.bool)
        pad[:, 0] = t == 0
        if mode == "reactive":
            plan = model.sample_actions(
                history, goals, remaining=left / GOAL_HORIZON, history_pad=pad, generator=generator, clamp=False
            )
        else:
            plan = planner(model, history, goals, steps_to_goal=left, history_pad=pad, generator=generator, clamp=False)
        actions = plan[:, : model.frameskip].cpu().numpy()
        if not np.isfinite(actions).all():
            raise ValueError("Nonfinite Push-T actions")
        for lane, chunk in zip(active, actions, strict=True):
            for action in chunk:
                _, _, success[lane], truncated, _ = envs[lane].step(action)
                steps[lane] += 1
                if truncated:
                    raise ValueError("Unexpected truncation before the evaluation budget")
                if success[lane]:
                    break
        keep = ~success[active]
        active = active[keep]
        if not len(active) or t + model.frameskip >= BUDGET:
            break
        previous, goals = current[keep], goals[keep]
        current = encode(np.stack([envs[i].render() for i in active]))
    return steps, success


def run(model, draws, output):
    from stable_worldmodel.envs.pusht.env import PushT

    envs = [PushT() for _ in range(CASES)]
    rows = []
    try:
        for seed, batch in zip(SEEDS, draws, strict=True):
            records = [
                {
                    "seed": seed,
                    "episode": batch["episode"][i],
                    "index": batch["index"][i],
                    "start": digest(torch.from_numpy(batch["start"][i]).permute(2, 0, 1)),
                    "goal": digest(torch.from_numpy(batch["goal"][i]).permute(2, 0, 1)),
                }
                for i in range(len(envs))
            ]
            for mode in MODES:
                steps, success = evaluate(envs, model, batch, seed, mode)
                for row, length, hit in zip(records, steps, success, strict=True):
                    row[f"{mode}_success"] = int(hit)
                    row[f"{mode}_steps"] = length
                print(f"seed={seed} mode={mode} successes={success.sum()}", flush=True)
            rows.extend(records)
    finally:
        for env in envs:
            env.close()
    with output.open("w") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    import h5py
    import hdf5plugin

    hdf5plugin.register(force=False)

    parser = argparse.ArgumentParser()
    for option in ("data", "checkpoint", "reference", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    model = load_policy(args.checkpoint, args.reference).model.to(args.device).requires_grad_(False)
    with h5py.File(args.data, "r") as data:
        run(model, (draw(data, seed) for seed in SEEDS), args.output)
