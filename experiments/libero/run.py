import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from torch_world.datasets.images import resize_images
from torch_world.evaluation import benchmark
from torch_world.losses import SIGReg
from torch_world.models import DreamerV3, LeWAM, RoboJEPA
from torch_world.models.dreamer import conv_decoder, conv_encoder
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


def augment(pixels):
    gain = torch.empty(len(pixels), 1, 1, 1, 1).uniform_(0.7, 1.15)
    return (pixels * gain).clamp(0, 1)


def lewam_window(frame, episode, goal):
    future = frame[:, None] + torch.arange(1, 5)
    valid = future <= goal[:, None]
    future = future.minimum(goal[:, None])
    return future, future - 1 - episode[:, None], valid


class SceneGoals:
    def __init__(self, starts, goals):
        self.starts = self._features(starts)
        self.goals = goals
        self.reset()

    @staticmethod
    def _features(images):
        features = F.avg_pool2d(images, 4).flatten(1)
        return F.normalize(features - features.mean(-1, keepdim=True))

    def reset(self):
        self.selected = None

    def __call__(self, current):
        if self.selected is None:
            scores = self._features(current) @ self.starts.T
            self.selected = self.goals[scores.argmax(-1)]
        return self.selected


def dreamer_input(pixels, states):
    return torch.cat([(pixels.flatten(-3) - 0.5) / 8, states], -1)


class DreamerEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual = conv_encoder(depth=4)
        self.project = nn.Sequential(nn.Linear(512 + 9, 128), nn.LayerNorm(128), nn.SiLU())

    def forward(self, obs):
        images = obs[:, :-9].reshape(-1, 3, 64, 64) * 8 + 0.5
        return self.project(torch.cat([self.visual(images), obs[:, -9:]], -1))


class DreamerDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual = conv_decoder(128, depth=4)
        self.state = nn.Linear(128, 9)

    def forward(self, z):
        return dreamer_input(self.visual(z), self.state(z))


class BehaviorCloning(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(27, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 28), nn.Tanh()
        )

    def forward(self, history):
        return self.net(history.flatten(1))


class DemoPlanner:
    def __init__(self, states, actions, lengths, cem=None):
        self.cem = cem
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
        best = score.argmin()
        seed = self.controls[ids[best]][None]
        if self.cem is None:
            return seed
        plan = self.cem(model, z, goal, initial_mean=seed, states=poses[best][None])
        refined = seed + (plan - seed).clamp(-0.08, 0.08)
        refined[..., 6::7] = seed[..., 6::7]
        return refined.clamp(-1, 1)


class PooledPatches(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.encoder = PatchTokens(backbone, size=112, normalize=True)

    def forward(self, x):
        tokens = self.encoder(x)
        side = int(tokens.size(1) ** 0.5)
        grid = tokens.transpose(1, 2).reshape(len(x), -1, side, side)
        return F.adaptive_avg_pool2d(grid, 4).flatten(2).transpose(1, 2)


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
            encoder=DreamerEncoder(),
            decoder=DreamerDecoder(),
            embed_dim=128,
            deter_dim=64,
            stoch=8,
            classes=8,
            hidden_dim=96,
            num_bins=51,
            actor_grad="reinforce",
            soft_continuation=True,
            horizon=15,
            replay_coef=0.3,
        )
        model.bins.copy_(torch.linspace(-1, 1, model.bins.numel()))
        return model
    raise ValueError(f"Unknown model {name}")


def train(name, episodes, updates, backbone=None):
    return next(train_checkpoints(name, episodes, [updates], backbone))


def optimize(model, optimizer, loss):
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    dreaming = isinstance(model, DreamerV3)
    norms = model.clip_grad_norm() if dreaming else [nn.utils.clip_grad_norm_(model.parameters(), 1.0)]
    if not torch.isfinite(loss) or not all(torch.isfinite(v) for v in norms):
        raise RuntimeError("Nonfinite loss or gradient")
    optimizer.step()
    if dreaming:
        model.update_target()


def train_checkpoints(name, episodes, budgets, backbone=None):
    torch.manual_seed(0)
    lengths = torch.tensor([d["observations"].size(1) for d in episodes])
    offsets = lengths.cumsum(0) - lengths
    actions = torch.cat([d["actions"][0] for d in episodes])
    states = torch.cat([d["states"][0] for d in episodes])
    mean, std = states.mean(0), states.std(0).clamp_min(0.001)
    states = (states - mean) / std
    if name == "nearest":
        yield DemoPlanner(states, actions, lengths.tolist()), (mean, std, None), []
        return
    if not budgets or min(budgets) < 1:
        raise ValueError("Training budgets must be positive")
    last_update = max(budgets)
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
    steps = {"lewam": 1, "bc": 4}.get(name, 12)
    for update in range(1, last_update + 1):
        start, episode = sample_windows(lengths, steps, 32, terminal=16 if dreaming else 0)
        frame = offsets[episode] + start
        action = frame - episode
        if name in ("lewam", "bc"):
            past = start[:, None] + torch.tensor([-8, -4, 0])
            history = past.clamp_min(0) + offsets[episode, None]
            if name == "bc":
                controls = actions[action[:, None] + torch.arange(4)]
                loss = F.mse_loss(model(states[history]), controls.flatten(1))
            else:
                goal = offsets[episode] + lengths[episode] - 1
                future, ids, valid = lewam_window(frame, episode, goal)
                controls = actions[ids]
                frames = torch.cat([history, future], dim=1)
                views = augment(pixels[torch.cat([frames, goal[:, None]], dim=1)])
                output = model(
                    views[:, :-1],
                    F.pad(controls, (0, 0, 2, 0)),
                    states[frames],
                    goal_pixels=views[:, -1],
                    goal_states=states[goal],
                    history_pad=past < 0,
                    action_valid=valid,
                    state_valid=valid,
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
        optimize(model, optimizer, loss)
        losses.append(loss.item())
        if update not in budgets:
            continue
        model.eval()
        targets = None
        if name == "robojepa":
            cem = CEM(4, 28, num_samples=32, num_elites=6, iterations=3, std=0.04, bounds=(-1, 1), keep_mean=True)
            targets = (Waypoints(features.split(lengths.tolist())), DemoPlanner(states, actions, lengths.tolist(), cem))
        elif name == "lewam":
            with torch.no_grad():
                last = offsets + lengths - 1
                goals = model.encode(pixels[last, None], states[last, None])[:, 0]
                targets = SceneGoals(pixels[offsets], goals)
        with torch.random.fork_rng(devices=[]):
            yield model, (mean, std, targets), losses.copy()
        if update < last_update:
            model.train()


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
        if isinstance(self.targets, SceneGoals):
            self.targets.reset()

    def inputs(self):
        lane = self.env.envs[0]
        robot = lane.robots[0]
        indices = list(robot._ref_joint_pos_indexes) + list(robot._ref_gripper_joint_pos_indexes)
        state = torch.as_tensor(lane.sim.data.qpos[indices], dtype=torch.float32)
        q = ((state - self.mean) / self.std)[None]
        if isinstance(self.model, (BehaviorCloning, DemoPlanner)):
            return None, q
        pixels = self.env.render_frame()
        size = 112 if isinstance(self.model, RoboJEPA) else 64
        if pixels.shape[-2:] != (size, size):
            pixels = resize_images(pixels.movedim(1, -1), size)
        return pixels.float() / 255, q

    def dreamer_action(self, obs, sample=False):
        self.history = (self.history + [obs])[-3:]
        actions = torch.stack(self.actions, 1) if self.actions else None
        posterior = self.model.encode(torch.stack(self.history, 1), actions)
        action = self.model.act(posterior[:, -1], sample=sample)
        self.actions = (self.actions + [action])[-2:]
        return action

    def _plan_chunk(self, observation):
        x, q = self.inputs()
        if isinstance(self.model, DreamerV3):
            return self.dreamer_action(dreamer_input(x, q))[:, None]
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
        goal = self.targets(x) if isinstance(self.targets, SceneGoals) else self.targets
        return self.model.sample_actions(history, goal, history_pad=pad).reshape(1, 1, 28)


def evaluate(env, model, targets, seeds):
    return benchmark(env, {"policy": Policy(model, targets, env)}, seeds=seeds)["policy"]


def online_seeds(count, evaluation):
    def index(seed):
        return np.random.default_rng(seed).integers(count)

    used = {index(seed) for seed in evaluation}
    if count - len(used) < 3:
        raise ValueError("Need three training starts outside evaluation")
    seeds = []
    seed = 0
    while len(seeds) < 3:
        position = index(seed)
        if position not in used:
            used.add(position)
            seeds.append(seed)
        seed += 1
    return seeds


@torch.no_grad()
def online_episode(policy, seed):
    env = policy.env
    env.reset(seed=seed)
    policy.reset()
    frames = [dreamer_input(*policy.inputs())]
    actions, rewards, terminated = [], [], []
    while True:
        plan = policy.dreamer_action(frames[-1], sample=True)
        executed = torch.zeros_like(plan).view(1, 4, 7)
        reward = plan.new_zeros(1)
        for step, action in enumerate(plan.view(1, 4, 7).unbind(1)):
            env.step(action)
            executed[:, step] = action
            reward += env.transition.reward
            if env.transition.done.item():
                break
        frames.append(dreamer_input(*policy.inputs()))
        actions.append(executed.flatten(1))
        rewards.append(reward)
        terminated.append(env.transition.terminated)
        if env.transition.done.item():
            return torch.cat(frames), torch.cat(actions), torch.cat(rewards), torch.cat(terminated)


def finetune_online(env, model, targets, evaluation, updates_per_episode):
    seeds = online_seeds(len(env._initial_states), evaluation)
    torch.manual_seed(0)
    optimizer = torch.optim.Adam(model.param_groups())
    policy = Policy(model, targets, env)
    replay = []
    for seed in seeds:
        model.eval()
        replay.append(online_episode(policy, seed))
        model.train()
        for _ in range(updates_per_episode):
            obs, actions, rewards, terminated = replay[torch.randint(len(replay), ()).item()]
            length = min(3, len(actions))
            start = torch.randint(len(obs) - length, (32, 1))
            frames = start + torch.arange(length + 1)
            ids = frames[:, :-1]
            loss = model(obs[frames], actions[ids], rewards[ids], terminated[ids])["loss"]
            optimize(model, optimizer, loss)
    model.eval()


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
    parser.add_argument("--updates", nargs="+", type=int, default=[400])
    parser.add_argument("--online-updates-per-episode", type=int, default=0)
    args = parser.parse_args()
    if args.online_updates_per_episode < 0 or (args.online_updates_per_episode and args.model != "dreamerv3"):
        parser.error("Online updates must be nonnegative and are only available for DreamerV3")
    with Path(__file__).with_name("results.csv").open() as file:
        tasks = {row["task"]: row for row in csv.DictReader(file)}
    if args.task not in tasks:
        parser.error(f"Unknown task {args.task}")
    row = tasks[args.task]
    size = 112 if args.model == "robojepa" else 64
    episodes = [load_libero(args.dataset, int(i), size=size) for i in row["demos"].split()]
    backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14") if args.model == "robojepa" else None
    seeds = [int(s) for s in row["seeds"].split()]
    with make(args.task, render_size=size, max_episode_steps=int(row["cap"])) as env:
        for model, targets, losses in train_checkpoints(args.model, episodes, args.updates, backbone):
            scores = evaluate(env, model, targets, seeds)
            loss = f"loss={losses[-1]:.5f} " if losses else ""
            print(f"updates={len(losses)} {loss}successes={scores['success'].sum().item()} episodes={len(seeds)}")
        if args.online_updates_per_episode:
            finetune_online(env, model, targets, seeds, args.online_updates_per_episode)
            scores = evaluate(env, model, targets, seeds)
            print(
                f"online_updates={3 * args.online_updates_per_episode} successes={scores['success'].sum().item()} episodes={len(seeds)}"
            )


if __name__ == "__main__":
    main()
