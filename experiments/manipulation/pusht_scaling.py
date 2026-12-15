import argparse
from pathlib import Path

import torch

from experiments.manipulation.control import Controller
from experiments.manipulation.jepa import STRIDE, train_encoder, video_encoder
from experiments.manipulation.pusht_ab import evaluate, load_cases, training_windows
from experiments.manipulation.run import build, train
from torch_world.nn import VideoTokens

BUDGETS = (5000, 15000, 30000, 50000)
HORIZONS = (2, 5, 10, 20)


def load_model(path, name, actions, device):
    encoder = VideoTokens(video_encoder(), normalize=True) if name == "robojepa" else None
    model = build(name, actions, encoder, control=True, chunk=STRIDE)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.to(device).eval()


def fit_curve(root, output, seed, name, device):
    train_set, _, _ = load_cases(root)
    data = training_windows(train_set, "B", device)
    encoder = train_encoder(data, 2000, seed=seed) if name == "robojepa" else None
    checkpoints = {step: output / f"{name}-{seed}-{step}.pt" for step in BUDGETS}
    _, loss = train(name, data, max(BUDGETS), encoder, control=True, seed=seed, checkpoints=checkpoints)
    print(f"model={name} seed={seed} loss={loss:.6f}", flush=True)


def evaluate_curve(root, output, seed, updates, horizon, device):
    train_set, seen, held_out = load_cases(root)
    actions = torch.cat([case["actions"] for case in train_set])
    direct = load_model(output / f"lewam-{seed}-{updates}.pt", "lewam", actions, device)
    robo = load_model(output / f"robojepa-{seed}-{updates}.pt", "robojepa", actions, device)
    path = output / f"rollouts-{seed}-{updates}-{horizon}.csv"
    evaluate(
        path,
        seen,
        held_out,
        Controller(direct, 2),
        Controller(robo, 2, cem_horizon=horizon),
        device,
        10,
        print,
        updates=updates,
        seed=seed,
    )
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("seed", type=int)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--train", choices=("robojepa", "lewam"))
    mode.add_argument("--updates", type=int, choices=BUDGETS)
    parser.add_argument("--horizon", type=int, choices=HORIZONS, default=2)
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.output.mkdir(exist_ok=True, parents=True)
    if args.train:
        fit_curve(args.root, args.output, args.seed, args.train, "cuda")
    else:
        evaluate_curve(args.root, args.output, args.seed, args.updates, args.horizon, "cuda")
