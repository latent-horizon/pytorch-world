import torch
from torch import nn
from torch.nn import functional as F

from torch_world.datasets.images import resize_images
from torch_world.evaluation import benchmark
from torch_world.losses import SIGReg
from torch_world.models import DreamerV3, LeWAM, RoboJEPA
from torch_world.nn import CLSEncoder, PatchTokens
from torch_world.planning import CEM, RecedingHorizon


def sample_windows(lengths, steps, batch_size, terminal=0):
    counts = lengths - steps
    if (counts < 1).any():
        raise ValueError("A demonstration is shorter than the requested window")
    ends = counts.cumsum(0)
    indices = torch.randint(int(ends[-1]), (batch_size,))
    if terminal:
        indices[:terminal] = ends[torch.randint(len(lengths), (terminal,))] - 1
    episode = torch.searchsorted(ends, indices, right=True)
    return indices - (ends - counts)[episode], episode


def chunk_targets(ids, rewards, terminated):
    batch = len(ids)
    return rewards[ids].reshape(batch, 3, 4).sum(-1), terminated[ids].reshape(batch, 3, 4).any(-1)


class Waypoints:
    def __init__(self, demos):
        self.demos = demos
        self.reset()

    def reset(self):
        self.path = None
        self.position = 0

    def __call__(self, current):
        if self.path is None:
            starts = torch.stack([demo[0] for demo in self.demos])
            self.path = self.demos[(starts - current).abs().flatten(1).mean(1).argmin().item()]
        candidates = self.path[self.position : self.position + 17]
        self.position += int((candidates - current).abs().flatten(1).mean(1).argmin())
        return self.path[min(self.position + 16, len(self.path) - 1)][None]


class PooledPatches(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.encoder = PatchTokens(backbone, size=56, normalize=True)

    def forward(self, x):
        tokens = self.encoder(x)
        return tokens.reshape(len(x), 2, 2, 2, 2, -1).mean((2, 4)).flatten(1, 2)


def build_model(name, actions, backbone):
    if name == "lewam":
        return LeWAM(
            CLSEncoder(img_size=64, patch_size=8, embed_dim=64, depth=2, num_heads=4),
            action_dim=7,
            embed_dim=64,
            history=3,
            chunk_size=4,
            dim=64,
            depth=2,
            num_heads=4,
            mlp_dim=128,
            state_dim=9,
            sigreg=SIGReg(128),
            action_mean=actions.mean(0),
            action_std=actions.std(0).clamp_min(0.01),
        )
    if name == "robojepa":
        return RoboJEPA(
            embed_dim=384,
            action_dim=28,
            predictor_dim=64,
            depth=2,
            num_heads=4,
            mlp_ratio=2,
            rollout_steps=2,
            encoder=PooledPatches(backbone),
        )
    if name == "dreamerv3":
        return DreamerV3(
            action_dim=28,
            img_size=64,
            cnn_depth=4,
            deter_dim=64,
            stoch=8,
            classes=8,
            hidden_dim=96,
            num_bins=51,
            horizon=5,
        )
    raise ValueError(f"Unknown model {name}")


def train(name, episodes, updates, backbone=None):
    torch.manual_seed(0)
    lengths = torch.tensor([d["observations"].size(1) for d in episodes])
    offsets = lengths.cumsum(0) - lengths
    pixels = torch.cat([d["observations"][0] for d in episodes]).float() / 255
    actions = torch.cat([d["actions"][0] for d in episodes])
    model = build_model(name, actions, backbone)
    if name == "lewam":
        states = torch.cat([d["states"][0] for d in episodes])
        mean, std = states.mean(0), states.std(0).clamp_min(0.001)
        states = (states - mean) / std
    elif name == "robojepa":
        features = torch.cat([model.encode(x[None])[0] for x in pixels.split(32)])
    else:
        rewards = torch.cat([d["rewards"][0] for d in episodes])
        terminated = torch.cat([d["terminated"][0] for d in episodes])

    dreaming = name == "dreamerv3"
    optimizer = (
        torch.optim.Adam(model.param_groups(actor_lr=3e-4))
        if dreaming
        else torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=5e-4, weight_decay=1e-3)
    )
    model.train()
    losses = []
    for _ in range(updates):
        start, episode = sample_windows(lengths, 4 if name == "lewam" else 12, 32, terminal=16 if dreaming else 0)
        frame = offsets[episode] + start
        action = frame - episode
        if name == "lewam":
            history = (start[:, None] + torch.tensor([-8, -4, 0])).clamp_min(0) + offsets[episode, None]
            frames = torch.cat([history, frame[:, None] + torch.arange(1, 5)], dim=1)
            goal = offsets[episode] + lengths[episode] - 1
            controls = actions[action[:, None] + torch.arange(4)]
            output = model(
                pixels[frames],
                F.pad(controls, (0, 0, 2, 0)),
                states[frames],
                goal_pixels=pixels[goal],
                goal_states=states[goal],
            )
            loss = output["loss"]
        else:
            ids = action[:, None] + torch.arange(12)
            controls = actions[ids].reshape(32, 3, 28)
            frames = frame[:, None] + torch.arange(0, 13, 4)
            if dreaming:
                obs = pixels[frames]
                reward, done = chunk_targets(ids, rewards, terminated)
                output = model(obs, controls, reward, done)
                with torch.no_grad():
                    posterior = model.encode(obs, controls)[:, :-1]
                imitation = F.mse_loss(model.act(posterior), controls)
                loss = output["loss"] + 20 * output["reward_loss"] + 10 * imitation
            else:
                loss = model(features[frames], F.pad(controls, (0, 0, 0, 1)))["loss"]
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norms = model.clip_grad_norm() if dreaming else [nn.utils.clip_grad_norm_(model.parameters(), 1.0)]
        if not torch.isfinite(loss) or not all(torch.isfinite(v) for v in norms):
            raise RuntimeError("Nonfinite loss or gradient")
        optimizer.step()
        if dreaming:
            model.update_target()
        losses.append(loss.item())
    model.eval()
    if name == "robojepa":
        targets = Waypoints(features.split(lengths.tolist()))
    elif name == "lewam":
        with torch.no_grad():
            last = lengths[0] - 1
            targets = (mean, std, model.encode(pixels[last][None, None], states[last][None, None])[:, 0])
    else:
        targets = None
    return model, targets, losses


class Policy(RecedingHorizon):
    def __init__(self, model, targets, env):
        if env.batch_size != 1:
            raise ValueError("Evaluate one LIBERO start at a time")
        super().__init__(self._plan_chunk, action_dim=7)
        self.model, self.targets, self.env = model, targets, env
        self.planner = CEM(
            horizon=4, action_dim=28, num_samples=96, num_elites=12, iterations=4, bounds=(-1, 1), keep_mean=True
        )
        self.reset()

    def reset(self):
        super().reset()
        self.history = []
        self.state = None
        self.previous = torch.zeros(1, 28)
        if isinstance(self.targets, Waypoints):
            self.targets.reset()

    def _plan_chunk(self, observation):
        pixels = self.env.render_frame()
        if pixels.shape[-2:] != (64, 64):
            pixels = resize_images(pixels.movedim(1, -1), 64)
        x = pixels.float() / 255
        if isinstance(self.model, DreamerV3):
            if self.state is None:
                self.state = self.model.initial(1)
            self.state = self.model.step(self.state, self.previous, x)
            self.previous = self.model.act(self.state)
            return self.previous[:, None]
        if isinstance(self.model, RoboJEPA):
            z = self.model.encode(x[:, None])
            return self.planner(self.model, z, self.targets(z[:, 0]))
        mean, std, goal = self.targets
        lane = self.env.envs[0]
        robot = lane.robots[0]
        indices = list(robot._ref_joint_pos_indexes) + list(robot._ref_gripper_joint_pos_indexes)
        state = torch.as_tensor(lane.sim.data.qpos[indices], dtype=torch.float32)
        z = self.model.encode(x[:, None], ((state - mean) / std)[None, None])
        self.history = (self.history + [z])[-self.model.history :]
        history = [self.history[0]] * (self.model.history - len(self.history)) + self.history
        return self.model.sample_actions(torch.cat(history, 1), goal).reshape(1, 1, 28)


def evaluate(env, model, targets, seeds):
    return benchmark(env, {"policy": Policy(model, targets, env)}, seeds=seeds)["policy"]


def main():
    import argparse
    import csv
    from pathlib import Path

    from torch_world.datasets import load_libero
    from torch_world.envs import make

    parser = argparse.ArgumentParser()
    parser.add_argument("task")
    parser.add_argument("model", choices=["lewam", "robojepa", "dreamerv3"])
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--updates", type=int, default=400)
    args = parser.parse_args()
    with Path(__file__).with_name("results.csv").open() as file:
        tasks = {row["task"]: row for row in csv.DictReader(file)}
    if args.task not in tasks:
        parser.error(f"Unknown task {args.task}")
    row = tasks[args.task]
    count = 16 if args.model == "lewam" else 8
    episodes = [load_libero(args.dataset, int(i)) for i in row["demos"].split()[:count]]
    backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14") if args.model == "robojepa" else None
    model, targets, losses = train(args.model, episodes, args.updates, backbone)
    seeds = [int(s) for s in row["seeds"].split()]
    with make(args.task, render_size=64, max_episode_steps=int(row["cap"])) as env:
        scores = evaluate(env, model, targets, seeds)
    print(f"loss={losses[-1]:.5f} successes={scores['success'].sum().item()} episodes={len(seeds)}")


if __name__ == "__main__":
    main()
