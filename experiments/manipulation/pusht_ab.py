import argparse
import csv
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.manipulation.control import GOAL_HORIZON, Controller, visual_input
from experiments.manipulation.jepa import POLICIES, STRIDE, train_encoder
from experiments.manipulation.run import Windows, digest, train
from experiments.manipulation.tasks import PUSH_T, PUSH_T_GOAL_STEP, TASKS, environment
from torch_world.benchmarks.lewam_prediction_audit import ranking_metrics
from torch_world.envs import PushT
from torch_world.planning import LeWAMHorizonPlanner

LONG = GOAL_HORIZON * STRIDE
TRAIN_GOAL = 20


def collect_slot(env, slot, count, training):
    offset = 0 if training else 20000
    length = LONG if training else PUSH_T_GOAL_STEP
    for seed in range(offset + slot, offset + 10000, count):
        rng = torch.Generator().manual_seed(seed)
        demo = env.world.collect(length + 1, noise=0, generator=rng)
        states = demo["states"]
        goal = states[:, PUSH_T_GOAL_STEP]
        if env.distance(states[:, 0], goal).item() < 0.02:
            continue
        hits = env.success(states[:, 1 : PUSH_T_GOAL_STEP + 1], goal)
        end = int(hits[0].nonzero()[0, 0]) + 1
        if training and end < STRIDE:
            continue
        env.world.reset(generator=torch.Generator().manual_seed(seed))
        if not torch.equal(env.state, states[:, 0]) or env.world.data[0].ncon:
            raise ValueError(f"Invalid reset for {seed}")
        return {
            "seed": seed,
            "end": end,
            "qpos": env.world.data[0].qpos.copy(),
            "states": states[0],
            "pixels": (demo["pixels"][0] * 255).round().byte(),
            "actions": demo["actions"][0, :-1],
        }
    raise ValueError(f"No valid episode for slot {slot}")


def collect_shard(root, shard, shards, demos=500, starts=100):
    torch.set_num_threads(1)
    root.mkdir(exist_ok=True, parents=True)
    with environment(PUSH_T) as env:
        for i in range(shard, demos + starts, shards):
            training = i < demos
            sample = collect_slot(env, i if training else i - demos, demos if training else starts, training)
            np.savez(root / f"{i}.npz", **sample)


class BalancedWindows(Windows):
    def __init__(self, demos, device="cpu", *, rewards=None, chunk=STRIDE):
        super().__init__(demos, device, rewards=rewards, chunk=chunk)
        if (self.episode_lengths < GOAL_HORIZON * chunk).any():
            raise ValueError(f"BalancedWindows requires at least {GOAL_HORIZON * chunk} actions per episode")

    def lewam_batch(self, indices, *, generator=None):
        device = indices.device
        shifts = torch.arange(len(indices), device=device) + torch.randint(
            GOAL_HORIZON, (), device=device, generator=generator
        )
        horizon = shifts.remainder(GOAL_HORIZON) + 1
        ep = self.window_episode[indices]
        available = self.episode_lengths[ep] - horizon * self.chunk + 1
        start = (torch.rand(len(indices), device=device, generator=generator) * available).long()
        return super().lewam_batch(self.episode_starts[ep] + start, horizon=horizon)


@contextmanager
def contacts(world):
    mj = world.mujoco
    previous = mj.get_mjcb_control()
    original_step = world.step
    lanes = {id(d): i for i, d in enumerate(world.data)}
    touched = torch.zeros(world.batch_size, dtype=torch.bool)
    pusher = world.model.body("pusher").id
    block = world.model.body("block").id

    def check(model, data, lane):
        if data.ncon and not touched[lane]:
            for contact in data.contact:
                if set(model.geom_bodyid[contact.geom]) == {pusher, block}:
                    touched[lane] = True
                    break

    def record(model, data):
        if previous is not None:
            previous(model, data)
        if id(data) in lanes:
            check(model, data, lanes[id(data)])

    def stepped(action):
        result = original_step(action)
        for lane, data in enumerate(world.data):
            if not touched[lane]:
                mj.mj_collision(world.model, data)
                check(world.model, data, lane)
        return result

    mj.set_mjcb_control(record)
    world.step = stepped
    try:
        yield touched
    finally:
        world.step = original_step
        mj.set_mjcb_control(previous)


class Dynamics(PushT):
    def __init__(self, count):
        super().__init__(batch_size=count, target=False, size=64)
        self.model.vis.quality.offsamples = 4

    def render(self):
        return self.state

    def pixels(self):
        return (super().render() * 255).round().byte()


@torch.no_grad()
def play(world, samples, horizon, policy, device):
    world.reset(torch.tensor(np.stack([s["qpos"] for s in samples])))
    if not torch.equal(world.state, torch.stack([s["states"][0] for s in samples])):
        raise ValueError("Reset mismatch")
    pixels = torch.stack([s["pixels"][0] for s in samples])
    goal = torch.stack([s["states"][horizon] for s in samples])
    images = torch.stack([s["pixels"][horizon] for s in samples])
    act = policy.episode(images.to(device), samples[0]["seed"])
    count = len(samples)
    done = torch.zeros(count, dtype=torch.bool)
    first = torch.zeros(count, dtype=torch.long)
    results = [None] * count
    step = 0
    with contacts(world) as touched:
        while not done.all():
            plan = act(pixels.to(device)).cpu()
            if plan.shape not in ((count, 1, 2), (count, STRIDE, 2)) or not (plan.abs() <= 1).all():
                raise ValueError("Invalid plan")
            for action in plan.unbind(1):
                world.step(action.masked_fill(done[:, None], 0))
                step += 1
                first[touched & ~done & (first == 0)] = step
                success = world.success(world.state, goal)
                finished = (success | (step == TASKS[PUSH_T])) & ~done
                errors = world.distance(world.state, goal) * 1000
                for lane in finished.nonzero().flatten().tolist():
                    results[lane] = {
                        "success": int(success[lane]),
                        "steps": step,
                        "contact_step": int(first[lane]),
                        "block_mm": float(errors[lane]),
                    }
                done |= finished
                if done.all():
                    return results
            pixels = world.pixels()


def candidates(world, sample, horizon, *, steps=STRIDE):
    actions = sample["actions"][:horizon]
    rng = torch.Generator().manual_seed(sample["seed"])
    count = world.batch_size
    noise = torch.randn(count, steps, 2, generator=rng)
    plans = (actions[-steps:] + noise * torch.linspace(0, 0.5, count)[:, None, None]).clamp(-1, 1)
    plans[-2] = 0
    plans[-1] = -plans[0]
    world.reset(torch.as_tensor(sample["qpos"]).expand(count, -1))
    for action in actions[:-steps]:
        world.step(action.expand(count, -1))
    for action in plans.unbind(1):
        world.step(action)
    goal = sample["states"][horizon].expand(count, -1)
    position = (world.state[:, :4] - goal[:, :4]).norm(dim=1) / world.radius
    angle = world.angle(world.state, goal) / world.max_angle
    costs = torch.maximum(position, angle)
    if costs[0] > 1e-5:
        raise ValueError("Reference plan failed exact replay")
    return plans, costs


@torch.no_grad()
def rank(world, samples, horizon, models, device, *, probe_steps=STRIDE):
    plans, actual = zip(*(candidates(world, s, horizon, steps=probe_steps) for s in samples), strict=True)
    actions = torch.stack(plans).flatten(0, 1).to(device)
    actual = torch.stack(actual)
    count = world.batch_size
    t = horizon - probe_steps
    lewam, robo = models
    lewam_score = None
    if lewam is not None:
        if probe_steps != STRIDE:
            raise ValueError("LeWAM ranking requires probe_steps == STRIDE")
        pixels = torch.stack([s["pixels"][[t - STRIDE, t, horizon]] for s in samples]).to(device)
        z = lewam.encode(visual_input(pixels))
        history = z[:, :2].repeat_interleave(count, 0)
        prediction = lewam.predict_future(history, F.pad(actions, (0, 0, 0, STRIDE)))[:, 0]
        cost = (prediction - z[:, 2].repeat_interleave(count, 0)).square().mean(-1)
        lewam_score = ranking_metrics(cost.cpu().view_as(actual), actual)
    ctx_start = max(0, t - 2)
    ctx_indices = [*range(ctx_start, t + 1), horizon]
    pixels = torch.stack([s["pixels"][ctx_indices] for s in samples]).to(device)
    z = robo.encode(pixels)
    past = torch.stack([s["actions"][ctx_start:t] for s in samples]).to(device)
    controls = torch.cat([past.repeat_interleave(count, 0), actions], 1) if t > ctx_start else actions
    rollout = robo.rollout(z[:, :-1].repeat_interleave(count, 0), controls)
    robo_cost = robo.cost(rollout, z[:, -1].repeat_interleave(count, 0))
    return [lewam_score, ranking_metrics(robo_cost.cpu().view_as(actual), actual)]


def load_sample(path):
    with np.load(path) as f:
        return {k: int(f[k]) if k in ("seed", "end") else torch.from_numpy(f[k]) for k in f.files}


def load_cases(root, demos=500, starts=100):
    train_set = [load_sample(root / f"{i}.npz") for i in range(demos)]
    held_out = [load_sample(root / f"{i}.npz") for i in range(demos, demos + starts)]
    seen = [
        s
        for s in train_set
        if s["end"] >= TRAIN_GOAL and (s["states"][0, 2:4] - s["states"][TRAIN_GOAL, 2:4]).norm() >= 0.02
    ][:starts]
    unique = {digest(s["pixels"][0]) for s in train_set + held_out}
    if len(seen) != starts or len(unique) != demos + starts:
        raise ValueError("Insufficient distinct cases")
    return train_set, seen, held_out


def training_windows(train_set, arm, device):
    examples = []
    for s in train_set:
        end = s["end"] if arm == "A" else LONG
        examples.append((s["pixels"][: end + 1], s["actions"][:end]))
    windows = Windows if arm == "A" else BalancedWindows
    return windows(examples, device, chunk=STRIDE)


def enable_determinism():
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def run(root, arm, seed, output, *, device="cuda", demos=500, starts=100, batch=10, updates=5000, encoder_updates=2000):
    torch.set_num_threads(2)
    enable_determinism()
    start = time.monotonic()

    def report(message):
        print(f"arm={arm} seed={seed} {message} elapsed={time.monotonic() - start:.1f}", flush=True)

    if arm not in ("A", "B") or starts % batch:
        raise ValueError("Expected A or B and equal-sized evaluation batches")
    train_set, seen, held_out = load_cases(root, demos, starts)
    data = training_windows(train_set, arm, device)
    report(f"windows={len(data.keys)}")
    encoder = train_encoder(data, encoder_updates, seed=seed)
    warmup = max(1, updates // 10) if updates > 1 else 0
    schedule = "cosine" if updates > 1 else None
    robo, loss = train("robojepa", data, updates, encoder, control=True, seed=seed, schedule=schedule, warmup=warmup)
    report(f"robojepa_loss={loss:.6f}")
    direct, loss = train("lewam", data, updates, control=True, seed=seed, schedule=schedule, warmup=warmup)
    report(f"lewam_loss={loss:.6f}")
    del data
    evaluate(output, seen, held_out, direct, robo, device, batch, report, arm=arm, seed=seed)


def evaluate(output, seen, held_out, direct, robo, device, batch, report, *, seed, arm=None, updates=None):
    train_horizon = (
        TRAIN_GOAL if arm == "A" or any(len(s["pixels"]) <= PUSH_T_GOAL_STEP for s in seen) else PUSH_T_GOAL_STEP
    )
    with output.open("w") as file, Dynamics(batch) as world, Dynamics(16) as simulator:
        writer = None
        for split, samples, horizon in (("held_out", held_out, PUSH_T_GOAL_STEP), ("train", seen, train_horizon)):
            if direct is None or robo.cem_horizon != 2:
                controllers = {"robojepa": robo}
                lewam_model = None
                probe_steps = min(robo.cem_horizon, horizon)
            else:
                direct.goal_steps = horizon // STRIDE
                policies = [direct]
                for steps in (0, 5):
                    planner = LeWAMHorizonPlanner(refinement_steps=steps)
                    policies.append(Controller(direct.model, 2, direct.goal_steps, planner=planner))
                policies.append(robo)
                controllers = dict(zip(POLICIES, policies, strict=True))
                lewam_model = direct.model
                probe_steps = STRIDE
            for i in range(0, len(samples), batch):
                group = samples[i : i + batch]
                rankings = rank(simulator, group, horizon, (lewam_model, robo.model), device, probe_steps=probe_steps)
                for name, policy in controllers.items():
                    stats = rankings[int(policy is robo)]
                    results = play(world, group, horizon, policy, device)
                    for j, (case, result) in enumerate(zip(group, results, strict=True)):
                        row = dict(
                            **({"arm": arm} if arm else {"updates": updates}),
                            seed=seed,
                            split=split,
                            case=case["seed"],
                            start=digest(case["pixels"][0]),
                            goal=digest(case["pixels"][horizon]),
                            policy=name,
                            **result,
                            agreement=stats["pairwise_agreement"][j],
                            pairs=stats["valid_pairs"][j],
                        )
                        if updates is not None:
                            row["cem_horizon"] = robo.cem_horizon if policy is robo else None
                        if writer is None:
                            writer = csv.DictWriter(file, fieldnames=row, lineterminator="\n")
                            writer.writeheader()
                        writer.writerow(row)
                file.flush()
                report(f"split={split} starts={i + batch}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("arm", choices=("A", "B"))
    parser.add_argument("seed", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    run(**vars(args))
