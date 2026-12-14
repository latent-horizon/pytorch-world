import argparse
import importlib
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from experiments.manipulation import lewam_suite as suite
from experiments.manipulation.lewam_reacher import joint_error, planning_policy, write_rows
from torch_world.nn import MLP
from torch_world.utils import fit


def split_rows(episodes, excluded, *, train=512, valid=32, frames=64):
    ids, starts, lengths = np.unique(episodes, return_index=True, return_counts=True)
    eligible = np.flatnonzero((lengths >= frames) & ~np.isin(ids, excluded))
    rng = np.random.default_rng(42)
    selected = rng.choice(eligible, train + valid, replace=False)
    rows = np.stack([starts[i] + np.sort(rng.choice(lengths[i], frames, replace=False)) for i in selected])
    if not np.all(episodes[rows] == ids[selected, None]):
        raise ValueError("Expected contiguous Reacher episodes")
    return rows[:train], rows[train:]


class JointHead(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = MLP([dim, 512, 256, 3])

    @staticmethod
    def targets(qpos):
        shoulder, wrist = qpos.unbind(-1)
        return torch.stack((shoulder.sin(), shoulder.cos(), wrist), dim=-1)

    def forward(self, z, qpos):
        return {"loss": F.mse_loss(self.net(z), self.targets(qpos))}

    def angles(self, z):
        sine, cosine, wrist = self.net(z).unbind(-1)
        return torch.stack((torch.atan2(sine, cosine), wrist), dim=-1)

    def cost(self, z, goal):
        shoulder, wrist = (self.angles(z) - self.angles(goal)).unbind(-1)
        wrapped = torch.atan2(shoulder.sin(), shoulder.cos())
        return torch.maximum(wrapped.square(), wrist.square())


def training_data(data, excluded):
    episodes = data["episode_idx" if "episode_idx" in data else "ep_idx"][:].reshape(-1)
    train, valid = split_rows(episodes, excluded)
    rows = np.concatenate((train, valid))
    pixels = np.empty((*rows.shape, *data["pixels"].shape[1:]), dtype=np.uint8)
    for group, indices in zip(pixels, rows, strict=True):
        group[:] = data["pixels"][indices]
    return {
        "pixels": pixels.reshape(-1, *pixels.shape[2:]),
        "qpos": data["qpos"][:][rows.ravel()],
        "episode": episodes[rows[:, 0]],
        "index": rows,
        "train_size": train.size,
    }


def fit_head(weights, examples, *, epochs=50):
    torch.manual_seed(42)
    agent = suite.policy(weights, 25, 42, "reactive", False)
    pixels = torch.from_numpy(examples["pixels"]).permute(0, 3, 1, 2)
    qpos = torch.from_numpy(examples["qpos"]).float()
    with torch.no_grad():
        latents = torch.cat([agent._enc(agent.transform["pixels"](x.to(agent.device))) for x in pixels.split(128)])
    size = int(examples["train_size"])
    data = TensorDataset(latents[:size].cpu(), qpos[:size])
    loader = DataLoader(data, batch_size=256, shuffle=True, generator=torch.Generator().manual_seed(42))
    head = JointHead(latents.size(-1))
    fit(head, loader, epochs=epochs, device=agent.device, inputs=tuple)
    head.requires_grad_(False)
    errors = joint_error(head.angles(latents).cpu().numpy(), qpos.numpy()).reshape(examples["index"].shape)
    summary = [
        {
            "split": "train" if i * len(err) < size else "validation",
            "episode": episode,
            "frames": len(err),
            "mean_error": float(err.mean()),
            "within_0.05": int((err < 0.05).sum()),
        }
        for i, (episode, err) in enumerate(zip(examples["episode"], errors, strict=True))
    ]
    return head, summary


def sweep(reference, data, weights, batch, seed, head):
    import stable_worldmodel as swm

    importlib.import_module(f"lewam.envs.{suite.PLUGINS['reacher']}_env")
    world_args, options = suite.settings("reacher", reference, data, len(batch["index"]))
    offset = options["goal_offset_steps"]
    world = swm.World(**world_args, image_shape=(224, 224))
    try:
        for horizon in (5, 10, 25):
            for mode in ("best_of_32", "gradient"):
                for score, cost in (("latent", None), ("joint", head.cost)):
                    agent = planning_policy(weights, offset, seed, horizon=horizon, mode=mode, goal_cost=cost)
                    hits, steps = suite.evaluate_agent(world, agent, batch, options)
                    print(seed, horizon, mode, score, int(hits.sum()), flush=True)
                    for index, hit, step in zip(batch["index"], hits, steps, strict=True):
                        yield {
                            "seed": seed,
                            "index": index,
                            "controller": mode,
                            "horizon": horizon,
                            "score": score,
                            "success": hit,
                            "steps": step,
                        }
    finally:
        world.close()


def main(args):
    import h5py
    import hdf5plugin

    hdf5plugin.register(force=False)
    sys.path.insert(0, str(args.reference.resolve()))
    weights = suite.models(args.checkpoint, args.device)
    _, options = suite.settings("reacher", args.reference, args.data)
    args.output.mkdir(exist_ok=True, parents=True)
    with h5py.File(args.data) as data:
        batches = {
            seed: suite.draw(data, options["goal_offset_steps"], seed, {"pixels", "qpos", "qvel", "target_pos"})
            for seed in suite.SEEDS
        }
        excluded = np.concatenate([batch["episode"] for batch in batches.values()])
        head, summary = fit_head(weights, training_data(data, excluded))
    write_rows(args.output / "head.csv", summary)
    for seed, batch in batches.items():
        rows = list(sweep(args.reference, args.data, weights, batch, seed, head))
        write_rows(args.output / f"planning-{seed}.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("reference", "checkpoint", "data", "output"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    main(parser.parse_args())
