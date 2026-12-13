from pathlib import Path
from typing import BinaryIO

import torch
from torch import Tensor

from torch_world.datasets.images import resize_images


def load_libero(path: str | Path | BinaryIO, episode: int, *, size: int = 64) -> dict[str, Tensor]:
    try:
        import h5py
    except ImportError as exc:
        raise ImportError("Reading LIBERO demonstrations requires h5py") from exc
    with h5py.File(path, "r") as file:
        demo = file[f"data/demo_{episode}"]
        obs = demo["obs"]
        frames = obs["agentview_rgb"]
        fields = [obs["joint_states"], obs["gripper_states"], demo["actions"], demo["rewards"], demo["dones"]]
        if len(frames) < 2 or any(len(field) != len(frames) for field in fields):
            raise ValueError("LIBERO arrays must have the same length and at least two samples")
        joints, gripper, actions, rewards, dones = (torch.from_numpy(field[()]) for field in fields)
        return {
            "observations": resize_images(frames[()], size).flip(-2)[None],
            "states": torch.cat((joints, gripper), dim=-1).float()[None],
            "actions": actions[None, 1:].float(),
            "rewards": rewards[None, 1:].float(),
            "terminated": dones[None, 1:].bool(),
        }
