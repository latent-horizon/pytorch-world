"""What does a world model trained on robot manipulation data get right? One cell per (task, encoder, seed).

    python run.py prepare                                          # cache the RoboDojo episodes at 64 x 64
    python run.py cell --task cube-single --encoder dinov2         # one cell
    python run.py grid --workers 2 --tasks cube-single scene       # every cell of these tasks not yet done
    python run.py grid --smoke                                     # a tiny run that checks the pipeline

Tasks come from three suites and three robots, all seen by one camera at 64 x 64:

- OGBench (UR5e arm, play data, MuJoCo): ``cube-single``, ``cube-double``, ``scene``, ``puzzle-3x3``. Held out: the
  100 validation episodes. Closed loop: OGBench's five evaluation goals, eight episodes each.
- RoboCasa (mobile Franka, 102 human demonstrations, MuJoCo): ``open-drawer``. Held out: the last ten demonstrations.
  Closed loop: their kitchens and initial states restored, their final frames as goals, RoboCasa's success check.
- RoboDojo (two ARX X5 arms, 100 demonstrations each, Isaac Sim): ``stack-bowls``, ``push-t``, ``fold-clothes``.
  Held out: the last ten demonstrations. RoboDojo scores policies in its own Isaac Sim client, so no closed loop.

Every model is the same ``RoboJEPA`` predictor, trained for the same number of updates on chunks of five actions, over
one of three frozen encoders that give an 8 x 8 grid of patch features: ``pixels`` (raw 8 x 8 pixel patches),
``dinov2`` (DINOv2 ViT-S/14 at 112 x 112) and ``vjepa21`` (V-JEPA 2.1 ViT-B/16 at 128 x 128). The ``random`` method
is uniformly random actions and ``replay`` replays the held-out demonstration; both are closed-loop baselines.

On held-out windows of five frames, five steps apart, a cell measures:

- ``rollout``: the L1 error of the model's open-loop prediction 1 to 4 chunks ahead from one frame, with the true
  actions, with the actions of another window, and of copying the first frame forward (persistence).
- ``rank``: where the true action sequence ranks among 64 (itself and the sequences of 63 other windows) when the
  model scores each by the latent distance of its rollout to the real frame 1 or 4 chunks ahead; 0 is best.

Each cell writes ``runs/<task>/<method>/seed<k>/metrics.json`` and, for models, ``training.json`` and ``model.pt``
(the predictor only). Finished cells are skipped, so an interrupted grid resumes. ``aggregate.py`` makes the tables.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader, Subset

from torch_world.datasets import TrajectoryDataset
from torch_world.models import RoboJEPA
from torch_world.nn.encoders import PatchTokens, VideoTokens
from torch_world.planning import CEM, RecedingHorizon

ROOT = Path(__file__).parent
CACHE = ROOT / "data"
TASKS = {
    "cube-single": ("ogbench", "visual-cube-single-play-v0"),
    "cube-double": ("ogbench", "visual-cube-double-play-v0"),
    "scene": ("ogbench", "visual-scene-play-v0"),
    "puzzle-3x3": ("ogbench", "visual-puzzle-3x3-play-v0"),
    "open-drawer": ("robocasa", "OpenDrawer"),
    "stack-bowls": ("robodojo", "stack_bowls"),
    "push-t": ("robodojo", "push_T"),
    "fold-clothes": ("robodojo", "fold_clothes"),
}
ENCODERS = ("pixels", "dinov2", "vjepa21")
BASELINES = ("random", "replay")
SEEDS = (0,)
SIZE, FRAMESKIP, WINDOW, GRID, CANDIDATES = 64, 5, 4, (8, 8), 64
ROBOCASA_CAMERA, HELD_OUT_DEMOS, PLAN_BATCH = "robot0_agentview_left", 10, 8
PLANNER = {
    "horizon": 5,
    "num_samples": 512,
    "num_elites": 64,
    "iterations": 20,
    "std": 0.5,
    "objective": "path",
    "execute": 2,
}
SCALE = {"steps": 10000, "batch": 64, "windows": 1024, "episodes": 8, "demos": HELD_OUT_DEMOS}
SMOKE = {"steps": 40, "batch": 8, "windows": 128, "episodes": 2, "demos": 1}


class Patchify(nn.Module):
    """Raw ``patch`` x ``patch`` pixel patches ``(N, P, 3 * patch**2)`` of images in [0, 1]."""

    def __init__(self, patch: int = 8):
        super().__init__()
        self.patch = patch

    def forward(self, x):
        return F.pixel_unshuffle(x, self.patch).flatten(2).transpose(1, 2)


def encoder(name):
    """A frozen encoder of 64 x 64 frames to an 8 x 8 grid of features, and its feature width."""
    if name == "pixels":
        return Patchify(), 192
    if name == "dinov2":
        return PatchTokens.from_hub("dinov2_vits14", size=112), 384
    return VideoTokens.from_hub("vjepa2_1_vit_base_384", size=128), 768


def build(name, action_dim):
    module, dim = encoder(name)
    return RoboJEPA(
        embed_dim=dim,
        action_dim=action_dim * FRAMESKIP,
        num_views=1,
        predictor_dim=256,
        depth=6,
        num_heads=4,
        window=WINDOW,
        rollout_steps=2,
        encoder=module,
    )


def robodojo_cache(task):
    return CACHE / f"{TASKS[task][1]}_{SIZE}.pt"


def prepare(tasks):
    """Fetch the head camera and joint arrays of every RoboDojo demonstration and cache them resized."""
    from huggingface_hub import HfFileSystem

    from torch_world.datasets import load_robodojo

    sys.path.insert(0, os.environ["XPOLICYLAB"])
    fs = HfFileSystem()
    for task in tasks:
        if TASKS[task][0] != "robodojo" or robodojo_cache(task).exists():
            continue
        pattern = f"datasets/RoboDojo-Benchmark/RoboDojo/data/RoboDojo/{TASKS[task][1]}/arx_x5/data/*.hdf5"
        episodes, tic = [], time.time()
        for path in sorted(fs.glob(pattern)):
            with fs.open(path, "rb", block_size=8 * 2**20) as file:
                episodes.append(load_robodojo(file, size=SIZE))
            print(f"{task}: {len(episodes)} episodes, {(time.time() - tic) / 60:.1f} min", flush=True)
        CACHE.mkdir(exist_ok=True)
        torch.save(episodes, robodojo_cache(task))


def data(task):
    """Training and held-out episodes as lists of ``{"observations": (N, T, 3, 64, 64) uint8, "actions": (N, T, A)}``.

    RoboDojo's joint targets become offsets from the current joint state, scaled to [-1, 1] by the 99th percentile of
    each joint's offsets in the training demonstrations: at 25 Hz a target is nearly the current state.
    """
    suite, name = TASKS[task]
    if suite == "ogbench":
        from torch_world.datasets import load_ogbench

        return [load_ogbench(name)], [load_ogbench(name, split="val")], {}
    if suite == "robocasa":
        from torch_world.datasets import load_robocasa

        loaded = [load_robocasa(robocasa_root(), i, camera=ROBOCASA_CAMERA, size=SIZE) for i in range(robocasa_count())]
        episodes = [{"observations": e["observations"], "actions": e["actions"]} for e in loaded]
        return episodes[:-HELD_OUT_DEMOS], episodes[-HELD_OUT_DEMOS:], {}
    episodes = torch.load(robodojo_cache(task))
    train = episodes[:-HELD_OUT_DEMOS]
    scale = torch.cat([(e["actions"] - e["states"])[0] for e in train]).abs().quantile(0.99, dim=0).clamp(min=1e-3)

    def offsets(e):
        return {"observations": e["observations"], "actions": ((e["actions"] - e["states"]) / scale).clamp(-1, 1)}

    return [offsets(e) for e in train], [offsets(e) for e in episodes[-HELD_OUT_DEMOS:]], {"scale": scale.tolist()}


def robocasa_root():
    from robocasa.utils.dataset_registry_utils import get_ds_path

    return get_ds_path(TASKS["open-drawer"][1], "human", split="pretrain")


def robocasa_count():
    return len(list(Path(robocasa_root()).glob("data/*/episode_*.parquet")))


def frames(observations):
    """Images ``(B, T, 3, H, W)``, uint8 or in [0, 1], as one camera view ``(B, T, 1, 3, H, W)`` in [0, 1]."""
    x = observations.float() / 255 if observations.dtype == torch.uint8 else observations
    return x.unsqueeze(2)


def encode(model, observations, device):
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        return model.encode(frames(observations.to(device)), GRID).float()


def train(model, episodes, device, seed):
    loader = DataLoader(
        ConcatDataset([TrajectoryDataset(e, window=WINDOW, frameskip=FRAMESKIP) for e in episodes]),
        batch_size=SCALE["batch"],
        shuffle=True,
        drop_last=True,
        num_workers=4,
        generator=torch.Generator().manual_seed(seed),
    )
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=3e-4, weight_decay=0.04)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-4, total_steps=SCALE["steps"], pct_start=0.05)
    log, step = {"tf_loss": [], "rollout_loss": []}, 0
    model.train()
    while step < SCALE["steps"]:
        for batch in loader:
            z = encode(model, batch["observations"], device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = model(z, batch["actions"].to(device))
            opt.zero_grad(set_to_none=True)
            out["loss"].backward()
            opt.step()
            sched.step()
            for k, values in log.items():
                values.append(out[k].item())
            step += 1
            if step == SCALE["steps"]:
                break
    model.eval()
    return {k: v[::50] for k, v in log.items()}


def held_out_windows(episodes):
    """``SCALE["windows"]`` held-out windows of five frames, the same for every encoder of a task."""
    windows = ConcatDataset([TrajectoryDataset(e, window=WINDOW + 1, frameskip=FRAMESKIP) for e in episodes])
    order = torch.randperm(len(windows), generator=torch.Generator().manual_seed(0))[: SCALE["windows"]]
    batch = [Subset(windows, order.tolist())[i] for i in range(len(order))]
    return torch.stack([b["observations"] for b in batch]), torch.stack([b["actions"] for b in batch])


@torch.no_grad()
def rollout(model, z0, actions, device):
    """Predicted latents ``(B, 1 + T, ...)`` from one frame ``z0`` ``(B, 1, ...)`` and chunks ``(B, T, A)``."""
    out = []
    for z, a in zip(z0.split(256), actions.split(256)):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out.append(model.rollout(z, a.to(device)).float())
    return torch.cat(out)


def l1(a, b):
    return (a - b).abs().flatten(2).mean(-1)


@torch.no_grad()
def diagnose(model, episodes, device):
    """Open-loop prediction error and the rank of the true actions on held-out windows."""
    observations, actions = held_out_windows(episodes)
    z = torch.cat([encode(model, o, device) for o in observations.split(256)])
    shuffled = actions.roll(1, 0)
    pred = rollout(model, z[:, :1], actions[:, :WINDOW], device)
    wrong = rollout(model, z[:, :1], shuffled[:, :WINDOW], device)
    result = {
        "model": l1(pred[:, 1:], z[:, 1:]).cpu().tolist(),
        "shuffled": l1(wrong[:, 1:], z[:, 1:]).cpu().tolist(),
        "persistence": l1(z[:, :1].expand_as(z[:, 1:]), z[:, 1:]).cpu().tolist(),
    }
    ranks = {1: [], WINDOW: []}
    for group in torch.arange(len(z)).split(CANDIDATES):
        n = len(group)
        if n < CANDIDATES:
            break
        z0 = z[group, :1].repeat_interleave(n, 0)
        candidates = actions[group, :WINDOW].repeat(n, 1, 1)
        for k in ranks:
            future = rollout(model, z0, candidates[:, :k], device)[:, -1]
            goal = z[group, k].repeat_interleave(n, 0)
            cost = (future - goal).abs().flatten(1).mean(1).view(n, n)
            true = cost.diagonal()[:, None]
            ranks[k] += (cost < true).sum(1).cpu().tolist()
    return {"rollout": result, "rank": {str(k): v for k, v in ranks.items()}}


class HeldActions:
    """Plans one action per chunk and holds it for the chunk's ``FRAMESKIP`` steps, as the recorded actions are smooth."""

    def __init__(self, model):
        self.model = model

    def rollout(self, z, actions):
        return self.model.rollout(z, actions.repeat(1, 1, FRAMESKIP))

    def cost(self, z, goal):
        return self.model.cost(z, goal)


def policy(model, action_dim, goal, device):
    """CEM over one held action per chunk of five toward the goal's latent, replanned after two chunks."""
    cem = CEM(action_dim=action_dim, bounds=(-1, 1), **{k: v for k, v in PLANNER.items() if k != "execute"})

    @torch.no_grad()
    def plan(obs):
        z = encode(model, obs[:, None], device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            plans = [cem(HeldActions(model), *batch) for batch in zip(z.split(PLAN_BATCH), goal.split(PLAN_BATCH))]
        return torch.cat(plans).float().cpu().repeat(1, 1, FRAMESKIP)

    return RecedingHorizon(plan, action_dim=action_dim, execute=PLANNER["execute"])


def random_actions(n, action_dim, generator):
    return lambda obs: torch.rand(n, action_dim, generator=generator) * 2 - 1


def replayed_actions(actions):
    steps = iter(actions)
    return lambda obs: next(steps, torch.zeros(actions.shape[-1]))[None]


def ogbench_closed_loop(task, method, model, device, seed):
    from torch_world.envs import OGBench

    n, success = SCALE["episodes"], {}
    for task_id in range(1, 6):
        world = OGBench(TASKS[task][1], task_id=task_id, batch_size=n)
        world.reset(seed=1000 * (seed + 1) + task_id)
        if method == "random":
            act = random_actions(n, world.action_dim, torch.Generator().manual_seed(seed))
        else:
            goal = encode(model, world.goal[:, None], device)[:, 0]
            act = policy(model, world.action_dim, goal, device)
        obs = world.render()
        reached = torch.zeros(n, dtype=torch.bool)
        while not world.transition.done.all():
            obs = world.step(act(obs))
            reached |= world.transition.success.cpu()
        world.close()
        success[str(task_id)] = reached.tolist()
    return success


def robocasa_closed_loop(method, model, episodes, device, seed):
    from torch_world.datasets import load_robocasa_scene
    from torch_world.envs import RoboCasa

    world = RoboCasa(TASKS["open-drawer"][1], split="pretrain", batch_size=1, size=SIZE, camera=ROBOCASA_CAMERA)
    first = robocasa_count() - HELD_OUT_DEMOS
    generator = torch.Generator().manual_seed(seed)
    success, steps = [], []
    for i, demo in enumerate(episodes[: SCALE["demos"]]):
        world.reset(scenes=[load_robocasa_scene(robocasa_root(), first + i)])
        if method == "random":
            act = random_actions(1, world.action_dim, generator)
        elif method == "replay":
            act = replayed_actions(demo["actions"][0])
        else:
            goal = encode(model, demo["observations"][:, -1:], device)[:, 0]
            act = policy(model, world.action_dim, goal, device)
        obs = world.render()
        for _ in range(int(1.5 * demo["actions"].shape[1])):
            obs = world.step(act(obs))
            if world.transition.done[0]:
                break
        success.append(bool(world.transition.success[0]))
        steps.append(int(world.elapsed[0]))
    world.close()
    return {"held-out": success}, steps


def run_cell(task, method, seed, out_dir, device):
    out = out_dir / task / method / f"seed{seed}"
    if (out / "metrics.json").exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    tic, suite = time.time(), TASKS[task][0]
    torch.manual_seed(seed)
    result = {"task": task, "suite": suite, "method": method, "seed": seed}
    model, held_out = None, None
    if method in ENCODERS:
        train_episodes, held_out, extra = data(task)
        model = build(method, held_out[0]["actions"].shape[-1]).to(device)
        if (out / "model.pt").exists() and (out / "training.json").exists():
            model.load_state_dict(torch.load(out / "model.pt", map_location=device), strict=False)
            model.eval()
            training = json.loads((out / "training.json").read_text())
        else:
            log = train(model, train_episodes, device, seed)
            training = {"train_minutes": (time.time() - tic) / 60, "steps": SCALE["steps"], "losses": log, **extra}
            state = {k: v for k, v in model.state_dict().items() if not k.startswith("encoder.")}
            torch.save(state, out / "model.pt")
            (out / "training.json").write_text(json.dumps(training))
        del train_episodes
        result |= diagnose(model, held_out, device)
        result["train_minutes"] = training["train_minutes"]
    if suite == "ogbench" and method != "replay":
        result["success"] = ogbench_closed_loop(task, method, model, device, seed)
    elif suite == "robocasa":
        held_out = held_out or data(task)[1]
        result["success"], result["steps"] = robocasa_closed_loop(method, model, held_out, device, seed)
    result |= {"planner": PLANNER, "scale": SCALE, "minutes": (time.time() - tic) / 60}
    (out / "metrics.json").write_text(json.dumps(result))


def cells(tasks):
    for task in tasks:
        suite = TASKS[task][0]
        for seed in SEEDS:
            for method in ENCODERS:
                yield task, method, seed
        if suite != "robodojo":
            yield task, "random", SEEDS[0]
        if suite == "robocasa":
            yield task, "replay", SEEDS[0]


def run_grid(out_dir, workers, tasks):
    pending = [c for c in cells(tasks) if not (out_dir / c[0] / c[1] / f"seed{c[2]}" / "metrics.json").exists()]
    print(f"{len(pending)} cells to run, {workers} at a time", flush=True)
    running, failed, tic = [], [], time.time()
    while pending or running:
        while pending and len(running) < workers:
            task, method, seed = pending.pop(0)
            log = out_dir / task / method / f"seed{seed}" / "log.txt"
            log.parent.mkdir(parents=True, exist_ok=True)
            cmd = [sys.executable, "-u", __file__, "cell", "--task", task, "--method", method, "--seed", str(seed)]
            cmd += ["--out", str(out_dir)] + (["--smoke"] if SCALE is SMOKE else [])
            handle = log.open("w")
            running.append(
                ((task, method, seed), subprocess.Popen(cmd, stdout=handle, stderr=subprocess.STDOUT), handle)
            )
        time.sleep(5)
        for cell, proc, handle in list(running):
            if proc.poll() is not None:
                running.remove((cell, proc, handle))
                handle.close()
                if proc.returncode:
                    failed.append(cell)
                status = "done" if proc.returncode == 0 else f"FAILED ({proc.returncode})"
                print(f"{(time.time() - tic) / 60:6.1f} min  {'/'.join(map(str, cell))}  {status}", flush=True)
    print(f"finished in {(time.time() - tic) / 60:.1f} min, {len(failed)} failed: {failed}", flush=True)
    return int(bool(failed))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("prepare", "cell", "grid"))
    parser.add_argument("--task", choices=TASKS)
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS), help="grid and prepare: these only")
    parser.add_argument("--method", choices=(*ENCODERS, *BASELINES))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=None, help="runs/ (runs/smoke/ with --smoke) by default")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--smoke", action="store_true", help="a tiny run that checks the pipeline")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.smoke:
        global SCALE
        SCALE = SMOKE
    if args.out is None:
        args.out = ROOT / "runs" / "smoke" if args.smoke else ROOT / "runs"
    if args.mode == "prepare":
        prepare(args.tasks)
    elif args.mode == "cell":
        run_cell(args.task, args.method, args.seed, args.out, device)
    else:
        sys.exit(run_grid(args.out, args.workers, args.tasks))


if __name__ == "__main__":
    main()
