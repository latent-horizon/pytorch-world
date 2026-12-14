import argparse
import csv
import importlib
import json
import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint as recompute

from experiments.manipulation.pusht import CASES, MODES, SEEDS
from experiments.manipulation.run import digest
from torch_world.benchmarks.lewam_reference import initialize_local_from_reference
from torch_world.models.jepa import LeWAM, LeWAMEncoder
from torch_world.planning import LeWAMHorizonPlanner

PLUGINS = {
    "cube": "cube",
    "scene": "scene",
    "puzzle": "puzzle",
    "reacher": "reacher_visible_target",
    "pointmaze": "pointmaze",
    "tworoom": None,
    "drawer": "dexmimicgen",
    "transport": "dexmimicgen",
    "toolhang": "robomimic_gc",
}


def draw(data, offset, seed, columns, *, excluded=()):
    steps = data["step_idx"][:].reshape(-1).astype(np.int64)
    episodes = data["episode_idx" if "episode_idx" in data else "ep_idx"][:].reshape(-1)
    ids, groups = np.unique(episodes, return_inverse=True)
    last = np.zeros(len(ids), dtype=np.int64)
    np.maximum.at(last, groups, steps)
    valid = np.flatnonzero(steps + offset <= last[groups])
    if len(excluded):
        valid = valid[~np.isin(episodes[valid], list(excluded))]
    rows = np.sort(valid[np.random.default_rng(seed).choice(len(valid) - 1, CASES, replace=False)])
    if np.any(episodes[rows] != episodes[rows + offset]) or np.any(steps[rows] + offset != steps[rows + offset]):
        raise ValueError("Goal must be in the same episode at the requested offset")
    batch = {"index": rows, "episode": episodes[rows], "step": steps[rows]}
    for key in columns:
        batch[key] = np.stack([data[key][rows], data[key][rows + offset]], axis=1)
    return batch


class Endpoints:
    def __init__(self, batch, offset):
        self.batch = batch
        self.offset = offset
        self.column_names = batch.keys() - {"index", "episode", "step"}

    def load_chunk(self, episodes, starts, ends):
        if not np.array_equal(episodes, self.batch["episode"]) or not np.array_equal(starts, self.batch["step"]):
            raise ValueError("Unexpected episode or start")
        if not np.array_equal(ends, self.batch["step"] + self.offset + 1):
            raise ValueError("Unexpected goal offset")
        pairs = []
        for i in range(len(starts)):
            pair = {k: self.batch[k][i] for k in self.column_names}
            pair["pixels"] = torch.from_numpy(pair["pixels"]).permute(0, 3, 1, 2)
            pairs.append(pair)
        return pairs


def models(checkpoint, device, *, checkpoint_dynamics=False):
    from lewam.models.lewam import LeWAM as Reference

    cfg = json.loads((checkpoint / "lewam_config.json").read_text())
    upstream = Reference(cfg)
    upstream.load_state_dict(torch.load(checkpoint / "lewam_best.pt", map_location="cpu", weights_only=True))
    local = LeWAM(
        LeWAMEncoder(),
        cfg["action_raw_dim"],
        goal_type=cfg["goal_type"],
        history=cfg["history_len"],
        chunk_size=cfg["num_actions_pred"],
        frameskip=cfg["fs"],
        num_states=cfg["num_states_pred"],
        feature_dim=64,
        projector_norm="batch",
        action_mean=torch.tensor(cfg["action_mean"]),
        action_std=torch.tensor(cfg["action_std"]),
        dropout=cfg["dropout"],
        flow_steps=cfg["n_flow_steps"],
    )
    initialize_local_from_reference(local, SimpleNamespace(model=upstream))
    for model in (upstream, local):
        model.to(device).eval().requires_grad_(False)
    if checkpoint_dynamics:
        upstream.predict_states = partial(recompute, upstream.predict_states, use_reentrant=False)
        local.predict_future = partial(recompute, local.predict_future, use_reentrant=False)
    return cfg, upstream, local


def policy(weights, offset, seed, mode, reference, *, planner=None):
    from lewam.eval.planners import LeWAMPlanner
    from lewam.eval.policy import LeWAMPolicy
    from torchvision.transforms import v2

    cfg, upstream, local = weights
    transform = v2.Compose(
        [
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            v2.Resize(cfg["img_size"]),
        ]
    )
    horizon = offset // cfg["fs"]
    args = {
        "model": upstream,
        "cfg": cfg,
        "frameskip": cfg["fs"],
        "action_dim": cfg["action_raw_dim"],
        "h0": horizon,
        "flow_seed": seed,
        "transform": {"pixels": transform, "goal": transform},
    }
    if reference:
        if mode == "reactive":
            return LeWAMPolicy(**args)
        return LeWAMPlanner(
            **args,
            plan_mode="grad" if mode == "gradient" else "best_of_k",
            grad_tr=0.01,
            grad_steps=5,
            grad_all_k=True,
            exec_actions_per_plan=cfg["fs"],
        )

    class LocalPolicy(LeWAMPolicy):
        def _enc(self, x):
            return local.encode(x[:, None])[:, 0]

        def _propose(self, info_dict, replan, history, history_pad):
            goal = self._goal_latents(info_dict, replan)
            kwargs = {"history_pad": history_pad, "generator": self._flow_generator(self.device), "clamp": False}
            if mode == "reactive":
                actions = local.sample_actions(history, goal, remaining=self._h_norm(replan), **kwargs)
            else:
                actions = planner(local, history, goal, steps_to_goal=self._steps_left[replan], **kwargs)
            return local.normalize_actions(actions[:, : self.num_exec_actions])

    if planner is None:
        planner = LeWAMHorizonPlanner(
            horizon=cfg["H_max"], noise_horizon=horizon, refinement_steps=5 if mode == "gradient" else 0
        )
    return LocalPolicy(**args)


def settings(task, reference, data, count=CASES):
    from omegaconf import OmegaConf

    base = reference / "configs/eval"
    cfg = OmegaConf.merge(OmegaConf.load(base / "base.yaml"), OmegaConf.load(base / f"{task}.yaml"))
    cfg.world.num_envs = count
    cfg.world.max_episode_steps = 2 * cfg.eval.eval_budget
    if "env_meta" in cfg.world:
        cfg.world.env_meta = str(reference / cfg.world.env_meta)
    if "model_xml_h5" in cfg.world:
        cfg.world.model_xml_h5 = str(data)
    return OmegaConf.to_container(cfg.world, resolve=True), OmegaConf.to_container(cfg.eval, resolve=True)


def evaluate_agent(world, agent, batch, options):
    offset = options["goal_offset_steps"]
    world.set_policy(agent)
    results = world.evaluate(
        dataset=Endpoints(batch, offset),
        start_steps=batch["step"].tolist(),
        episodes_idx=batch["episode"].tolist(),
        goal_offset=offset,
        eval_budget=options["eval_budget"],
        callables=options["callables"],
    )
    hits = results["episode_successes"].astype(int)
    steps = np.asarray(agent._step)
    if np.any((steps < 1) | (steps > options["eval_budget"]) | ((hits == 0) & (steps != options["eval_budget"]))):
        raise ValueError("Unexpected episode duration")
    return hits, steps


def run(task, reference, data, weights, batch, seed, *, corrected=False, completed=()):
    import stable_worldmodel as swm

    world_args, options = settings(task, reference, data, len(batch["index"]))
    if PLUGINS[task]:
        plugin = importlib.import_module(f"lewam.envs.{PLUGINS[task]}_env")
    if corrected and (task != "drawer" or batch["proprio"].shape[-1] != 38):
        raise ValueError("Corrected scoring requires the 38-dimensional Drawer observations")
    world = swm.World(**world_args, image_shape=(224, 224))
    offset = options["goal_offset_steps"]
    if corrected:
        original = plugin._EEF1
        plugin._EEF1 = slice(19, 22)
    try:
        for mode in MODES:
            for upstream in (False,) if corrected else (False, True):
                name = "reference" if upstream else "torch_world"
                if (mode, name) in completed:
                    continue
                agent = policy(weights, offset, seed, mode, upstream)
                hits, steps = evaluate_agent(world, agent, batch, options)
                print(task, seed, mode, name, int(hits.sum()), flush=True)
                yield mode, name, hits.tolist(), steps.tolist()
    finally:
        if corrected:
            plugin._EEF1 = original
        world.close()


def records(task, seed, batch, results):
    rows = []
    for i, pixels in enumerate(batch["pixels"]):
        start, goal = torch.from_numpy(pixels).permute(0, 3, 1, 2)
        rows.append(
            {
                "task": task,
                "seed": seed,
                "episode": batch["episode"][i],
                "step": batch["step"][i],
                "index": batch["index"][i],
                "start": digest(start),
                "goal": digest(goal),
            }
        )
    for mode, implementation, hits, lengths in results:
        key = mode if implementation == "torch_world" else f"reference_{mode}"
        for row, hit, length in zip(rows, hits, lengths, strict=True):
            row[f"{key}_success"] = hit
            row[f"{key}_steps"] = length
    return rows


def evaluate(args):
    import h5py
    import hdf5plugin

    hdf5plugin.register(force=False)
    sys.path.insert(0, str(args.reference.resolve()))
    _, options = settings(args.task, args.reference, args.data)
    weights = models(args.checkpoint, args.device, checkpoint_dynamics=options["goal_offset_steps"] >= 50)
    columns = {"pixels"}
    for call in options["callables"]:
        for arg in call["args"].values():
            if arg.get("in_dataset", True):
                columns.add(arg["value"].removeprefix("goal_"))
    with h5py.File(args.data, "r") as data, args.output.open("w") as file:
        for seed in SEEDS:
            batch = draw(data, options["goal_offset_steps"], seed, columns)
            results = run(args.task, args.reference, args.data, weights, batch, seed, corrected=args.corrected)
            rows = records(args.task, seed, batch, results)
            if seed == SEEDS[0]:
                writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
                writer.writeheader()
            writer.writerows(rows)
            file.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=PLUGINS)
    for key in ("reference", "checkpoint", "data", "output"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--corrected", action="store_true")
    evaluate(parser.parse_args())
