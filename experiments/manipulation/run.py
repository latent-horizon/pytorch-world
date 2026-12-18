import argparse
import copy
import csv
import hashlib
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from experiments.manipulation.control import GOAL_HORIZON, Controller, check_features, train_actor, visual_input
from experiments.manipulation.tasks import CUBE, TASKS, demonstrate, environment, frame, hit, reset, task_id
from torch_world.losses import SIGReg
from torch_world.models import DreamerV3, LeWAM, RoboJEPA
from torch_world.models.jepa import LeWAMEncoder
from torch_world.nn import CLSEncoder, PatchTokens, VideoTokens
from torch_world.utils import fit
from torch_world.utils.batchnorm import recompute_batchnorm

CHUNK = 4
POLICIES = ("zero", "nearest", "bc", "lewam", "robojepa", "dreamerv3")


def features(images):
    return F.avg_pool2d(images.float() / 255, 4).flatten(1)


class Windows:
    def __init__(self, demos, device="cpu", *, rewards=None, chunk=CHUNK):
        self.chunk = chunk
        pixels, actions = zip(*demos, strict=True)
        lengths = torch.tensor([len(a) for a in actions])
        if chunk < 1 or (lengths < chunk).any() or any(len(x) != len(a) + 1 for x, a in demos):
            raise ValueError("Expected a full action chunk with one more observation per demonstration")
        if rewards is not None:
            if any(r.shape != (len(a),) for r, a in zip(rewards, actions, strict=True)):
                raise ValueError("Expected one reward per action")
            self.rewards = torch.cat(rewards).float().to(device)
        self.pixels = torch.cat(pixels).to(device)
        self.actions = torch.cat(actions).to(device)
        episode = torch.arange(len(demos)).repeat_interleave(lengths - chunk + 1)
        start = torch.arange(len(episode)) + episode * (chunk - 1)
        self.actions_at = (start[:, None] + torch.arange(chunk)).to(device)
        self.frames_at = (start[:, None] + episode[:, None] + torch.arange(chunk + 1)).to(device)
        self.goal_steps = min(GOAL_HORIZON, int(lengths.median()) // chunk)
        self.starts = ((lengths + 1).cumsum(0) - lengths - 1)[episode].to(device)
        self.ends = ((lengths + 1).cumsum(0)[episode] - 1).to(device)
        self.episode_lengths = lengths.to(device)
        counts = lengths - chunk + 1
        self.episode_starts = (counts.cumsum(0) - counts).to(device)
        self.window_episode = episode.to(device)
        pooled = torch.cat([features(x) for x in self.pixels.split(128)])
        self.keys = torch.cat([pooled[self.frames_at[:, 0]], pooled[self.ends]], 1)

    def batch(self, indices):
        return (
            self.pixels[self.frames_at[indices]],
            self.actions[self.actions_at[indices]],
            self.pixels[self.ends[indices]],
        )

    def lewam_batch(self, indices, *, horizon=None):
        current = self.frames_at[indices, 0]
        start, end = self.starts[indices], self.ends[indices]
        history = torch.stack([current - self.chunk, current], 1)
        if horizon is None:
            horizon = torch.randint(1, GOAL_HORIZON + 1, current.shape, device=current.device)
            horizon = torch.minimum(horizon, (end - current) // self.chunk)
        offset = torch.arange(2 * self.chunk, device=current.device)
        valid = current[:, None] + offset < end[:, None]
        action_ids = self.actions_at[indices, :1] + offset
        return {
            "history_pixels": visual_input(
                self.pixels[torch.where(history < start[:, None], current[:, None], history)]
            ),
            "history_pad": history < start[:, None],
            "future_pixels": visual_input(self.pixels[current + self.chunk, None]),
            "goal_pixels": visual_input(self.pixels[current + horizon * self.chunk]),
            "remaining": horizon.float() / GOAL_HORIZON,
            "actions": self.actions[action_ids.masked_fill(~valid, 0)].masked_fill(~valid[..., None], 0),
            "action_valid": valid,
        }

    def outcomes(self, indices):
        terminated = self.frames_at[indices, 1:] == self.ends[indices, None]
        return self.rewards[self.actions_at[indices]], terminated

    def candidates(self, pixels, goal):
        query = torch.cat([features(pixels), features(goal)], 1)
        distance = (self.keys - query).square().mean(1)
        indices = distance.topk(min(len(distance), 32), largest=False).indices
        return self.actions[self.actions_at[indices]]


class GoalLeWAM(LeWAM):
    def forward(self, pixels, actions, goal):
        return super().forward(pixels, actions, goal_pixels=goal)


class SampledLeWAM(LeWAM):
    def forward(self, batch):
        return self.forward_windows(**batch)


class Cloning(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(6, 32, 5, 2, 2),
            nn.SiLU(),
            nn.Conv2d(32, 64, 5, 2, 2),
            nn.SiLU(),
            nn.Conv2d(64, 64, 3, 2, 1),
            nn.SiLU(),
            nn.Flatten(),
            nn.Linear(4096, 128),
            nn.SiLU(),
            nn.Linear(128, CHUNK * dim),
            nn.Tanh(),
        )

    def predict(self, pixels, goal):
        return self.net(torch.cat([pixels, goal], 1).float() / 255).reshape(len(pixels), CHUNK, -1)

    def forward(self, pixels, actions, goal):
        return {"loss": F.mse_loss(self.predict(pixels[:, 0], goal), actions)}


def build(name, actions, backbone, *, control=False, chunk=CHUNK):
    dim = actions.size(-1)
    if name == "bc":
        return Cloning(dim)
    if name == "lewam":
        if control:
            return SampledLeWAM(
                LeWAMEncoder(crop_size=58, compact=True),
                dim,
                goal_type="sampled",
                history=2,
                chunk_size=2 * chunk,
                frameskip=chunk,
                num_states=1,
                feature_dim=64,
                projector_norm="batch",
                action_mean=actions.mean(0),
                action_std=actions.std(0).clamp_min(0.01),
                dropout=0.1,
            )
        return GoalLeWAM(
            CLSEncoder(img_size=64, patch_size=8, embed_dim=64, depth=2, num_heads=4),
            dim,
            embed_dim=64,
            history=1,
            chunk_size=CHUNK,
            dim=64,
            depth=2,
            num_heads=4,
            mlp_dim=128,
            sigreg=SIGReg(128),
            action_mean=actions.mean(0),
            action_std=actions.std(0).clamp_min(0.01),
        )
    if name == "robojepa":
        if isinstance(backbone, VideoTokens):
            return RoboJEPA(
                embed_dim=backbone.dim,
                action_dim=dim,
                predictor_dim=192,
                depth=4,
                num_heads=4,
                encoder=backbone,
                normalize_output=True,
            )
        return RoboJEPA(
            embed_dim=384,
            action_dim=dim,
            predictor_dim=96,
            depth=2,
            num_heads=4,
            rollout_steps=2 if control else CHUNK,
            encoder=PatchTokens(backbone, size=56, normalize=True),
            normalize_output=True,
        )
    if name == "dreamerv3":
        return DreamerV3(
            dim,
            in_channels=6 if control else 3,
            cnn_depth=8,
            deter_dim=128,
            stoch=16,
            classes=16,
            hidden_dim=128,
            cost_on="stoch",
        )
    raise ValueError(name)


def train(
    name,
    data,
    updates,
    backbone=None,
    *,
    control=False,
    seed=0,
    checkpoints=None,
    schedule=None,
    warmup=0,
    batch_size=32,
):
    torch.manual_seed(seed)
    device = data.pixels.device
    model = build(name, data.actions.cpu(), backbone, control=control, chunk=data.chunk).to(device)
    if name == "robojepa":
        encoded = torch.cat([model.encode(x[:, None])[:, 0] for x in data.pixels.split(64)])

    def inputs(indices):
        if name == "robojepa":
            return encoded[data.frames_at[indices]], data.actions[data.actions_at[indices]]
        if control and name == "lewam":
            return (data.lewam_batch(indices),)
        pixels, actions, goal = data.batch(indices)
        if name == "bc":
            return pixels, actions, goal
        if name == "lewam":
            return pixels.float() / 255, actions, goal.float() / 255
        return pixels.float() / 255, actions

    rng = torch.Generator().manual_seed(seed)
    batches = torch.randint(len(data.keys), (updates, batch_size), generator=rng).to(device)
    if control and name == "dreamerv3":
        loss = train_actor(model, data, batches)
        return Controller(model.eval(), data.actions.size(-1)), loss
    sampled = control and name == "lewam"
    completed = 0

    def save_step():
        nonlocal completed
        completed += 1
        if completed in checkpoints:
            with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
                snapshot = copy.deepcopy(model)
                recompute_batchnorm(snapshot, batches[: min(50, completed)], lambda indices: snapshot(*inputs(indices)))
                torch.save(snapshot.state_dict(), checkpoints[completed])
            print(f"model={name} step={completed} checkpoint={checkpoints[completed]}", flush=True)

    log = fit(
        model,
        batches,
        epochs=1,
        clip=1.0,
        inputs=inputs,
        lr=1.5e-4 if sampled else 5e-4,
        step=save_step if checkpoints else None,
        schedule=schedule,
        warmup=warmup,
    )
    if sampled:
        with torch.no_grad():
            images = data.pixels[data.frames_at[batches[0], 0]]
            spread = check_features(model.encode(visual_input(images[:, None]))[:, 0])
            print(f"lewam_feature_std={spread:.6f}", flush=True)
    if not torch.isfinite(torch.tensor(log["loss"])).all():
        raise RuntimeError(f"Nonfinite {name} loss")

    if control and name != "bc":
        return Controller(model, data.actions.size(-1), data.goal_steps), log["loss"][-1]

    def policy(pixels, goal):
        if name == "bc":
            return model.predict(pixels, goal)
        candidates = data.candidates(pixels, goal)
        pair = torch.cat([pixels, goal])[:, None].float() / 255
        current, target = model.encode(pair).unbind(0)
        context = current[None].expand(len(candidates), *current.shape)
        if name == "lewam":
            predicted = model.predict_future(context, candidates)
        else:
            predicted = model.rollout(context, candidates)
        scores = model.cost(predicted, target)
        if not scores.isfinite().all():
            raise RuntimeError(f"Nonfinite {name} costs")
        return candidates[scores.argmin()][None]

    return policy, log["loss"][-1]


def digest(image):
    return hashlib.sha256(image.contiguous().numpy().tobytes()).hexdigest()[:16]


def verify_pairs(rows, policies, seeds):
    expected = {(s, p) for s in seeds for p in policies}
    if len(rows) != len(expected) or {(r["seed"], r["policy"]) for r in rows} != expected:
        raise ValueError("Incomplete or duplicate paired episodes")
    if len({(r["seed"], r["start"], r["goal"]) for r in rows}) != len(seeds):
        raise ValueError("Start or goal changed across policies")
    if len({(r["start"], r["goal"]) for r in rows}) != len(seeds):
        raise ValueError("Repeated start and goal")


def cases(env, count, offset, *, training=False, min_actions=CHUNK):
    for i in range(count):
        for seed in range(offset + i, offset + 10000, count):
            demo = demonstrate(env, seed, training=training, first_hit=training)
            if demo is not None and (offset or len(demo[1]) >= min_actions):
                yield seed, demo
                break
        else:
            raise RuntimeError(f"No valid demonstration for slot {i}")


@torch.no_grad()
def rollout(env, seed, demo, policy, device):
    pixels, _, start = demo
    obs = reset(env, seed, start)
    if not torch.equal(obs, pixels[0]):
        raise ValueError(f"Reset mismatch at seed {seed}")
    goal = pixels[-1:].to(device)
    plan_actions = policy.episode(goal, seed) if isinstance(policy, Controller) else lambda x: policy(x, goal)
    chunk = policy.model.frameskip if isinstance(policy, Controller) and isinstance(policy.model, LeWAM) else CHUNK
    total = 0.0
    steps = 0
    while True:
        plan = plan_actions(obs[None].to(device))[0].cpu()
        if plan.shape not in ((1, env.action_dim), (chunk, env.action_dim)) or not (plan.abs() <= 1).all():
            raise ValueError("Invalid action plan")
        for action in plan:
            obs = frame(env.step(action[None]))
            steps += 1
            total += env.transition.reward.item()
            success = hit(env)
            if success or env.transition.done.item():
                return {
                    "start": digest(pixels[0]),
                    "goal": digest(pixels[-1]),
                    "success": int(success),
                    "steps": steps,
                    "reward": total,
                }


def run(task, demos=100, updates=1000, starts=100, device="cpu", backbone=None, *, control=False):
    if min(demos, updates, starts) < 1 or max(demos, starts) > 10000:
        raise ValueError("Invalid pilot budget")
    if task == CUBE and (demos % 5 or starts % 5):
        raise ValueError("OGBench requires equal counts for all five goals")
    torch.set_num_threads(2)
    with environment(task) as env:
        examples = list(cases(env, demos, 0, training=control))
        rewards = [demo[2] for _, demo in examples] if control else None
        data = Windows([demo[:2] for _, demo in examples], device, rewards=rewards)
        print(f"task={task} train_seeds={[seed for seed, _ in examples]} windows={len(data.keys)}", flush=True)
        train_hashes = {digest(d[0][0]) for _, d in examples}
        if backbone is None:
            backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
        policies = {
            "zero": lambda x, g: torch.zeros(1, CHUNK, env.action_dim),
            "nearest": lambda x, g: data.candidates(x, g)[:1],
        }
        held_out = list(cases(env, starts, 10000))
        print(f"task={task} test_cases={len(held_out)}", flush=True)
        for name in POLICIES[2:]:
            policies[name], loss = train(name, data, updates, backbone, control=control)
            print(f"task={task} policy={name} step={updates} loss={loss:.5f}", flush=True)
        return evaluate(env, task, policies, held_out, train_hashes, device)


def evaluate(env, task, policies, held_out, train_hashes, device):
    rows, seeds = [], []
    for seed, demo in held_out:
        seeds.append(seed)
        if digest(demo[0][0]) in train_hashes:
            raise ValueError("Test frame appeared at a training reset")
        for name, policy in policies.items():
            result = rollout(env, seed, demo, policy, device)
            rows.append(
                dict(
                    task=task,
                    seed=seed,
                    goal_id=task_id(seed) if task == CUBE else "",
                    reference_steps=len(demo[1]),
                    policy=name,
                    **result,
                )
            )
        if len(seeds) % 10 == 0:
            print(f"task={task} paired_starts={len(seeds)}", flush=True)
    verify_pairs(rows, policies, seeds)
    return rows


def save(rows, path, policies=POLICIES):
    episodes = {}
    for row in rows:
        key = row["task"], row["seed"]
        shared = {k: row[k] for k in ("task", "seed", "goal_id", "start", "goal", "reference_steps")}
        episode = episodes.setdefault(key, shared.copy())
        policy = row["policy"]
        if any(episode[k] != v for k, v in shared.items()) or f"{policy}_success" in episode:
            raise ValueError(f"Conflicting results for {key}")
        for metric in ("success", "steps", "reward"):
            episode[f"{policy}_{metric}"] = row[metric]
    records = list(episodes.values())
    if any(f"{policy}_success" not in row for row in records for policy in policies):
        raise ValueError("Missing policy results")
    with Path(path).open("w") as file:
        writer = csv.DictWriter(file, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--demos", type=int, default=100)
    parser.add_argument("--updates", type=int, default=1000)
    parser.add_argument("--starts", type=int, default=100)
    parser.add_argument("--control", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    save(run(args.task, args.demos, args.updates, args.starts, args.device, control=args.control), args.output)
