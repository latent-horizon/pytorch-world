import argparse
import csv
import importlib
import sys
from pathlib import Path

import numpy as np
import torch

from experiments.manipulation import lewam_suite as suite
from torch_world.planning import LeWAMHorizonPlanner

TOLERANCES = (0.05, 0.10, 0.20)
REPEAT = 2
CONFIRMATION_SEEDS = (100, 101, 102)


def planning_policy(weights, offset, seed, *, horizon=5, mode="gradient", goal_cost=None):
    cfg = weights[0]
    if not 0 < horizon <= offset or horizon % cfg["fs"]:
        raise ValueError("Planning horizon must cover whole action blocks up to the goal")
    planner = LeWAMHorizonPlanner(
        horizon=cfg["H_max"],
        noise_horizon=offset // cfg["fs"],
        rollout_limit=horizon // cfg["fs"],
        refinement_steps=5 if mode == "gradient" else 0,
        goal_cost=goal_cost,
    )
    return suite.policy(weights, offset, seed, mode, False, planner=planner)


def prior_episodes():
    root = Path(__file__).parent
    with (root / "lewam_suite.csv").open() as file:
        excluded = {int(r["episode"]) for r in csv.DictReader(file) if r["task"] == "reacher"}
    with (root / "reacher/head.csv").open() as file:
        excluded.update(int(r["episode"]) for r in csv.DictReader(file))
    return excluded


def confirmation_batches(data, offset, excluded):
    used = set(excluded)
    for seed in CONFIRMATION_SEEDS:
        batch = suite.draw(data, offset, seed, {"pixels", "qpos", "qvel", "target_pos"}, excluded=used)
        used.update(batch["episode"])
        yield seed, batch


def confirm(reference, data, weights, batch, seed):
    import stable_worldmodel as swm

    importlib.import_module(f"lewam.envs.{suite.PLUGINS['reacher']}_env")
    world_args, options = suite.settings("reacher", reference, data, len(batch["index"]))
    offset = options["goal_offset_steps"]
    agents = {
        "gradient_5": planning_policy(weights, offset, seed),
        "gradient_25": suite.policy(weights, offset, seed, "gradient", False),
    }
    world = swm.World(**world_args, image_shape=(224, 224))
    results = []
    try:
        for name, agent in agents.items():
            hits, steps = suite.evaluate_agent(world, agent, batch, options)
            results.append((name, "torch_world", hits, steps))
    finally:
        world.close()
    return suite.records("reacher", seed, batch, results)


def joint_error(positions, goal):
    shoulder, wrist = np.moveaxis(positions - goal, -1, 0)
    return np.maximum(np.abs((shoulder + np.pi) % (2 * np.pi) - np.pi), np.abs(wrist))


def first_hits(errors, lengths):
    step = np.arange(errors.shape[1]) // REPEAT + 1
    hit = (errors[:, :, None] < TOLERANCES) & (step[None, :, None] <= lengths[:, None, None])
    return np.where(hit.any(axis=1), hit.argmax(axis=1) // REPEAT + 1, 0)


def simulate(model, qpos, qvel, actions):
    import mujoco
    from mujoco import rollout

    batch, count, steps, dim = actions.shape
    initial = np.column_stack((np.zeros(batch), qpos, qvel))
    controls = actions.reshape(batch * count, steps, dim).repeat(REPEAT, axis=1)
    states, _ = rollout.rollout(model, mujoco.MjData(model), initial.repeat(count, axis=0), controls)
    return states[:, :, 1 : 1 + model.nq].reshape(batch, count, steps * REPEAT, model.nq)


@torch.no_grad()
def candidates(weights, batch, seed, offset, simulator):
    cfg, _, model = weights
    if (model.frameskip, offset) != (5, 25):
        raise ValueError("Expected five-action blocks and a 25-action Reacher goal")
    agent = suite.policy(weights, offset, seed, "best_of_32", False)
    images = batch["pixels"]
    inputs = agent._prepare_info({"pixels": images[:, :1], "goal": images[:, 1:]})
    start, goal = [agent._enc(inputs[key][:, 0].to(agent.device)) for key in ("pixels", "goal")]
    planner = LeWAMHorizonPlanner(horizon=cfg["H_max"], refinement_steps=0)
    count = planner.num_samples
    history = start.new_zeros(len(start), model.history, model.embed_dim)
    history[:, -1] = start
    history = history.repeat_interleave(count, 0)
    pad = torch.ones(history.shape[:2], dtype=torch.bool, device=agent.device)
    pad[:, -1] = False
    target = goal.repeat_interleave(count, 0)
    generator = agent._flow_generator(agent.device)
    blocks = []
    costs = []
    for left in range(offset // model.frameskip, 0, -1):
        remaining = history.new_full((len(history),), min(left / planner.horizon, 1.0))
        actions = model.sample_actions(
            history, target, remaining=remaining, history_pad=pad, generator=generator, clamp=False
        )
        block = model.normalize_actions(actions[:, : model.frameskip])
        history, pad = planner._next(model, history, pad, block)
        blocks.append(model.denormalize_actions(block))
        costs.append((history[:, -1] - target).square().mean(-1))
    plans = torch.cat(blocks, dim=1).reshape(len(start), count, offset, -1).cpu().numpy()
    short, long = torch.stack([costs[0], costs[-1]]).reshape(2, len(start), count).cpu().numpy()
    qpos = simulate(simulator, batch["qpos"][:, 0], batch["qvel"][:, 0], plans)
    errors = joint_error(qpos, batch["qpos"][:, 1, None, None])
    for i, index in enumerate(batch["index"]):
        for j in range(count):
            yield {
                "seed": seed,
                "index": index,
                "candidate": j,
                "cost_5": short[i, j],
                "error_5": errors[i, j, model.frameskip * REPEAT - 1],
                "cost_25": long[i, j],
                "error_25": errors[i, j, -1],
            }


def evaluate(reference, data, weights, batch, seed):
    import stable_worldmodel as swm

    importlib.import_module(f"lewam.envs.{suite.PLUGINS['reacher']}_env")

    class ReacherWorld(swm.World):
        def _get_actions(self):
            actions = super()._get_actions()
            self.controls.append(actions.copy())
            return actions

    world_args, options = suite.settings("reacher", reference, data, len(batch["index"]))
    offset = options["goal_offset_steps"]
    for task in ("qpos_match", "easy"):
        world_args["task"] = task
        world = ReacherWorld(**world_args, image_shape=(224, 224))
        calls = [c for c in options["callables"] if task == "qpos_match" or c["method"] != "set_target_qpos"]
        try:
            for interval in (5, 1):
                for mode in suite.MODES:
                    agent = suite.policy(weights, offset, seed, mode, False)
                    agent.num_exec_actions = interval
                    world.set_policy(agent)
                    world.controls = []
                    result = world.evaluate(
                        dataset=suite.Endpoints(batch, offset),
                        start_steps=batch["step"].tolist(),
                        episodes_idx=batch["episode"].tolist(),
                        goal_offset=offset,
                        eval_budget=options["eval_budget"],
                        callables=calls,
                    )
                    envs = [env.unwrapped for env in world.envs.envs]
                    if any(env.action_repeat != REPEAT for env in envs):
                        raise ValueError("Expected two physics steps per Reacher control")
                    if task == "easy":
                        rewards = np.array([env._cumulative_reward for env in envs])
                        yield task, mode, interval, rewards.tolist()
                    else:
                        actions = np.stack(world.controls, axis=1)
                        actions[np.arange(actions.shape[1]) >= agent._step[:, None]] = 0
                        if not np.isfinite(actions).all():
                            raise ValueError("Non-finite controls in an active Reacher episode")
                        simulator = envs[0].dmc_env.physics.model.ptr
                        qpos = simulate(simulator, batch["qpos"][:, 0], batch["qvel"][:, 0], actions[:, None])
                        errors = joint_error(qpos[:, 0], batch["qpos"][:, 1, None])
                        hits = first_hits(errors, agent._step)
                        expected = np.where(result["episode_successes"], agent._step, 0)
                        if not np.array_equal(hits[:, 0], expected):
                            raise ValueError("Simulated first hits disagree with the released Reacher environment")
                        yield task, mode, interval, hits.tolist()
        finally:
            world.close()


def records(batch, seed, results):
    rows = {}
    for task, mode, interval, values in results:
        for index, value in zip(batch["index"], values, strict=True):
            row = rows.setdefault(
                (index, mode, interval), {"seed": seed, "index": index, "controller": mode, "interval": interval}
            )
            if task == "easy":
                row["easy_reward"] = value
            else:
                for threshold, step in zip(TOLERANCES, value, strict=True):
                    row[f"hit_{threshold:.2f}"] = step
    if len(rows) != len(batch["index"]) * len(suite.MODES) * 2 or any(len(row) != 8 for row in rows.values()):
        raise ValueError("Missing Reacher results")
    return list(rows.values())


def write_rows(path, rows):
    with path.open("w") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main(args):
    import h5py
    import hdf5plugin
    from dm_control.suite import reacher

    hdf5plugin.register(force=False)
    sys.path.insert(0, str(args.reference.resolve()))
    weights = suite.models(args.checkpoint, args.device)
    _, options = suite.settings("reacher", args.reference, args.data)
    offset = options["goal_offset_steps"]
    args.output.mkdir(exist_ok=True, parents=True)
    with h5py.File(args.data) as data:
        if args.confirm:
            rows = []
            for seed, batch in confirmation_batches(data, offset, prior_episodes()):
                rows.extend(confirm(args.reference, args.data, weights, batch, seed))
            write_rows(args.output / "confirmation.csv", rows)
            return
        simulator = reacher.easy().physics.model.ptr
        for seed in suite.SEEDS:
            batch = suite.draw(data, offset, seed, {"pixels", "qpos", "qvel", "target_pos"})
            plans = list(candidates(weights, batch, seed, offset, simulator))
            outcomes = records(batch, seed, evaluate(args.reference, args.data, weights, batch, seed))
            for name, rows in (("candidates", plans), ("outcomes", outcomes)):
                write_rows(args.output / f"{name}-{seed}.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("reference", "checkpoint", "data", "output"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--confirm", action="store_true")
    main(parser.parse_args())
