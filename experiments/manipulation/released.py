import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from experiments.manipulation.control import Controller
from experiments.manipulation.run import digest
from torch_world.benchmarks.lewam_arm import ArmConfig, make_model
from torch_world.benchmarks.lewam_reference import ReferenceLeWAM, initialize_local_from_reference


def load_policy(checkpoint, reference):
    settings = json.loads((checkpoint / "lewam_config.json").read_text())
    config = ArmConfig(
        reference=True,
        size=224,
        frameskip=5,
        history_stride=5,
        history=2,
        chunk_size=10,
        flow_steps=8,
        goal_mode="sampled",
    )
    mean, std = (torch.tensor(settings[key]) for key in ("action_mean", "action_std"))
    upstream = ReferenceLeWAM(config, reference, mean, std)
    upstream.model.load_state_dict(torch.load(checkpoint / "lewam_best.pt", weights_only=True, map_location="cpu"))
    model = make_model(config, action_mean=mean, action_std=std)
    initialize_local_from_reference(model, upstream)
    return Controller(model.eval(), 2, goal_steps=5)


@torch.inference_mode()
def evaluate_case(env, policy, seed, start, goal, image):
    env.reset(seed=seed, options={"state": start, "goal_state": goal})
    target = torch.from_numpy(image.copy()).permute(2, 0, 1)
    act = policy.episode(target[None], seed)
    steps = 0
    while steps < 50:
        pixels = torch.from_numpy(env.render().copy()).permute(2, 0, 1)
        if not steps:
            initial = digest(pixels)
        for action in act(pixels[None])[0]:
            _, _, success, truncated, _ = env.step(action.numpy())
            steps += 1
            if success or truncated or steps == 50:
                return {"seed": seed, "start": initial, "goal": digest(target), "success": int(success), "steps": steps}


def run(data, policy, seeds, output):
    from stable_worldmodel.envs.pusht.env import PushT

    env = PushT()
    rows = []
    try:
        for i, seed in enumerate(seeds):
            offset = int(data["ep_offset"][i])
            length = int(data["ep_len"][i])
            index = offset + int(np.random.default_rng(i + 42).integers(length - 25))
            start, goal = data["state"][[index, index + 25]].astype(float)
            result = evaluate_case(env, policy, seed, start, goal, data["pixels"][index + 25])
            rows.append(dict(episode=i, index=index, **result))
    finally:
        env.close()
    with output.open("w") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    import h5py

    parser = argparse.ArgumentParser()
    for option in ("data", "checkpoint", "reference", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(3)
    with Path(__file__).with_name("control.csv").open() as file:
        seeds = [int(row["seed"]) for row in csv.DictReader(file) if row["task"] == "PushT-v0"]
    with h5py.File(args.data, "r") as data:
        run(data, load_policy(args.checkpoint, args.reference), seeds, args.output)
