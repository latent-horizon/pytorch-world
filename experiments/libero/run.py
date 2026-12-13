import torch
from torch import nn
from torch.nn import functional as F

from torch_world.datasets.images import resize_images
from torch_world.evaluation import benchmark
from torch_world.losses import SIGReg
from torch_world.models import DreamerV3, LeWAM, RoboJEPA
from torch_world.nn import CLSEncoder, PatchTokens
from torch_world.planning import RecedingHorizon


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


def augment(pixels):
    gain = torch.empty(len(pixels), 1, 1, 1, 1).uniform_(0.7, 1.15)
    return (pixels * gain).clamp(0, 1)


def dreamer_input(pixels, states):
    pooled = F.avg_pool2d(pixels.reshape(-1, 3, 64, 64), 8).reshape(*states.shape[:-1], 192)
    return torch.cat([pooled - pooled.mean(-1, keepdim=True), states], -1)


class BehaviorCloning(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(27, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 28), nn.Tanh()
        )

    def forward(self, history):
        return self.net(history.flatten(1))


class DemoPlanner:
    def __init__(self, states, actions, lengths):
        histories, plans, poses = [], [], []
        for q, a in zip(states.split(lengths), actions.split([n - 1 for n in lengths]), strict=True):
            t = torch.arange(len(a) - 3)[:, None]
            histories.append(q[(t + torch.tensor([-8, -4, 0])).clamp_min(0)])
            plans.append(a[(t + torch.arange(16)).clamp_max(len(a) - 1)])
            poses.append(q[(t + torch.arange(0, 16, 4)).clamp_max(len(a))])
        self.history = torch.cat(histories)
        self.controls = torch.cat(plans).reshape(-1, 4, 28)
        self.states = torch.cat(poses)

    def candidates(self, history):
        distance = (self.history - history).abs().mean((1, 2))
        ids = distance.topk(min(32, len(distance)), largest=False).indices
        return ids, distance[ids]

    def nearest(self, history):
        ids, _ = self.candidates(history)
        return self.controls[ids[:1]]

    def __call__(self, model, z, goal, history):
        ids, distance = self.candidates(history)
        poses = self.states[ids]
        poses = history[:, -1:] + (poses - poses[:, :1])
        rollout = model.rollout(z.expand(len(ids), *z.shape[1:]), self.controls[ids], states=poses)
        score = model.cost(rollout, goal) + 0.1 * distance
        return self.controls[ids[score.argmin()]][None]


class PooledPatches(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.encoder = PatchTokens(backbone, size=56, normalize=True)

    def forward(self, x):
        tokens = self.encoder(x)
        return tokens.reshape(len(x), 2, 2, 2, 2, -1).mean((2, 4)).flatten(1, 2)


def build_model(name, actions, backbone):
    if name == "bc":
        return BehaviorCloning()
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
            state_dim=9,
            predictor_dim=64,
            depth=2,
            num_heads=4,
            mlp_ratio=2,
            rollout_steps=3,
            encoder=PooledPatches(backbone),
        )
    if name == "dreamerv3":
        model = DreamerV3(
            action_dim=28,
            encoder=nn.Sequential(nn.Linear(201, 128), nn.LayerNorm(128), nn.SiLU()),
            decoder=nn.Sequential(nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 201)),
            embed_dim=128,
            deter_dim=64,
            stoch=8,
            classes=8,
            hidden_dim=96,
            num_bins=51,
            actor_grad="reinforce",
            soft_continuation=True,
            horizon=5,
        )
        model.bins.copy_(torch.linspace(-1, 1, model.bins.numel()))
        return model
    raise ValueError(f"Unknown model {name}")


def train(name, episodes, updates, backbone=None):
    torch.manual_seed(0)
    lengths = torch.tensor([d["observations"].size(1) for d in episodes])
    offsets = lengths.cumsum(0) - lengths
    actions = torch.cat([d["actions"][0] for d in episodes])
    states = torch.cat([d["states"][0] for d in episodes])
    mean, std = states.mean(0), states.std(0).clamp_min(0.001)
    states = (states - mean) / std
    if name == "nearest":
        return DemoPlanner(states, actions, lengths.tolist()), (mean, std, None), []
    model = build_model(name, actions, backbone)
    if name != "bc":
        pixels = torch.cat([d["observations"][0] for d in episodes]).float() / 255
    if name == "robojepa":
        features = torch.cat([model.encode(x[None])[0] for x in pixels.split(32)])
        darker = torch.cat([model.encode(x[None] * 0.7)[0] for x in pixels.split(32)])
    elif name == "dreamerv3":
        rewards = torch.cat([d["rewards"][0] for d in episodes])
        terminated = torch.cat([d["terminated"][0] for d in episodes])

    dreaming = name == "dreamerv3"
    optimizer = (
        torch.optim.Adam(model.param_groups(lr=1e-3, actor_lr=1e-3))
        if dreaming
        else torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=5e-4, weight_decay=1e-3)
    )
    model.train()
    losses = []
    for _ in range(updates):
        start, episode = sample_windows(
            lengths, 4 if name in ("lewam", "bc") else 12, 32, terminal=16 if dreaming else 0
        )
        frame = offsets[episode] + start
        action = frame - episode
        if name in ("lewam", "bc"):
            steps = start[:, None] + torch.tensor([-8, -4, 0])
            history = steps.clamp_min(0) + offsets[episode, None]
            controls = actions[action[:, None] + torch.arange(4)]
            if name == "bc":
                loss = F.mse_loss(model(states[history]), controls.flatten(1))
            else:
                goal = offsets[episode] + lengths[episode] - 1
                frames = torch.cat([history, frame[:, None] + torch.arange(1, 5)], dim=1)
                views = augment(pixels[torch.cat([frames, goal[:, None]], dim=1)])
                output = model(
                    views[:, :-1],
                    F.pad(controls, (0, 0, 2, 0)),
                    states[frames],
                    goal_pixels=views[:, -1],
                    goal_states=states[goal],
                    history_pad=steps < 0,
                )
                loss = output["loss"]
        else:
            ids = action[:, None] + torch.arange(12)
            controls = actions[ids].reshape(32, 3, 28)
            frames = frame[:, None] + torch.arange(0, 13, 4)
            if dreaming:
                obs = dreamer_input(augment(pixels[frames]), states[frames])
                reward, done = chunk_targets(ids, rewards, terminated)
                output = model(obs, controls, reward, done)
                posterior = model.encode(obs, controls)[:, :-1]
                imitation = F.mse_loss(model.act(posterior), controls)
                loss = output["loss"] + 5 * output["reward_loss"] + 30 * imitation
            else:
                view = darker if torch.rand(()) < 0.5 else features
                loss = model(view[frames], controls, states[frames])["loss"]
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
        targets = (Waypoints(features.split(lengths.tolist())), DemoPlanner(states, actions, lengths.tolist()))
    elif name == "lewam":
        with torch.no_grad():
            last = lengths[0] - 1
            targets = model.encode(pixels[last][None, None], states[last][None, None])[:, 0]
    else:
        targets = None
    return model, (mean, std, targets), losses


class Policy(RecedingHorizon):
    def __init__(self, model, targets, env):
        if env.batch_size != 1:
            raise ValueError("Evaluate one LIBERO start at a time")
        super().__init__(self._plan_chunk, action_dim=7)
        self.model, self.env = model, env
        self.mean, self.std, self.targets = targets
        if isinstance(model, RoboJEPA):
            self.waypoints, self.planner = self.targets
        self.reset()

    def reset(self):
        super().reset()
        self.history = []
        self.actions = []
        if isinstance(self.model, RoboJEPA):
            self.waypoints.reset()

    def _plan_chunk(self, observation):
        lane = self.env.envs[0]
        robot = lane.robots[0]
        indices = list(robot._ref_joint_pos_indexes) + list(robot._ref_gripper_joint_pos_indexes)
        state = torch.as_tensor(lane.sim.data.qpos[indices], dtype=torch.float32)
        q = ((state - self.mean) / self.std)[None]
        if not isinstance(self.model, (BehaviorCloning, DemoPlanner)):
            pixels = self.env.render_frame()
            if pixels.shape[-2:] != (64, 64):
                pixels = resize_images(pixels.movedim(1, -1), 64)
            x = pixels.float() / 255
        if isinstance(self.model, DreamerV3):
            self.history = (self.history + [dreamer_input(x, q)])[-3:]
            actions = torch.stack(self.actions, 1) if self.actions else None
            posterior = self.model.encode(torch.stack(self.history, 1), actions)
            action = self.model.act(posterior[:, -1])
            self.actions = (self.actions + [action])[-2:]
            return action[:, None]
        current = self.model.encode(x[:, None], q[:, None]) if isinstance(self.model, LeWAM) else q[:, None]
        self.history = (self.history + [current])[-3:]
        history = torch.cat([self.history[0]] * (3 - len(self.history)) + self.history, 1)
        if isinstance(self.model, DemoPlanner):
            return self.model.nearest(history)
        if isinstance(self.model, BehaviorCloning):
            return self.model(history)[:, None]
        if isinstance(self.model, RoboJEPA):
            z = self.model.encode(x[:, None])
            return self.planner(self.model, z, self.waypoints(z[:, 0]), history)
        pad = torch.arange(3)[None] < 3 - len(self.history)
        return self.model.sample_actions(history, self.targets, history_pad=pad).reshape(1, 1, 28)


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
    parser.add_argument("model", choices=["lewam", "robojepa", "dreamerv3", "bc", "nearest"])
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--updates", type=int, default=400)
    args = parser.parse_args()
    with Path(__file__).with_name("results.csv").open() as file:
        tasks = {row["task"]: row for row in csv.DictReader(file)}
    if args.task not in tasks:
        parser.error(f"Unknown task {args.task}")
    row = tasks[args.task]
    episodes = [load_libero(args.dataset, int(i)) for i in row["demos"].split()]
    backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14") if args.model == "robojepa" else None
    model, targets, losses = train(args.model, episodes, args.updates, backbone)
    seeds = [int(s) for s in row["seeds"].split()]
    with make(args.task, render_size=64, max_episode_steps=int(row["cap"])) as env:
        scores = evaluate(env, model, targets, seeds)
    loss = f"loss={losses[-1]:.5f} " if losses else ""
    print(f"{loss}successes={scores['success'].sum().item()} episodes={len(seeds)}")


if __name__ == "__main__":
    main()
