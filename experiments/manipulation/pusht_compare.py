import argparse
import csv
import json
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from experiments.manipulation.control import Controller, check_features, visual_input
from experiments.manipulation.jepa import STRIDE, train_encoder, video_encoder
from experiments.manipulation.pusht_ab import (
    Dynamics,
    candidates,
    enable_determinism,
    load_cases,
    play,
    rank,
    training_windows,
)
from experiments.manipulation.run import build, digest, train
from experiments.manipulation.tasks import PUSH_T_GOAL_STEP
from torch_world.benchmarks.lewam_prediction_audit import ranking_metrics
from torch_world.models import LeWM, RoboJEPA
from torch_world.nn import CLSEncoder, VideoTokens
from torch_world.planning import CEM, LeWAMHorizonPlanner
from torch_world.utils import fit

MODELS = ("lewam", "lewm", "robojepa")
CONTROLLERS = (
    "lewam",
    "lewam_best_of_32",
    "lewam_gradient",
    "lewm_cem",
    "lewm_mpc",
    "robojepa_h2",
    "robojepa_h5",
)
LEWM_HISTORY = 3


class LeWMWindows:
    def __init__(self, demos, device="cpu", *, chunk=STRIDE, history=LEWM_HISTORY):
        self.chunk = chunk
        self.history = history
        span = history * chunk
        pixels, actions = zip(*demos, strict=True)
        lengths = torch.tensor([len(a) for a in actions])
        if chunk < 1 or history < 1 or (lengths < span).any() or any(len(x) != len(a) + 1 for x, a in demos):
            raise ValueError(f"Expected at least {span} actions and one extra observation per demonstration")
        self.pixels = torch.cat(pixels).to(device)
        raw_actions = torch.cat(actions).float()
        self.action_mean = raw_actions.mean(0).to(device)
        self.action_std = raw_actions.std(0).clamp_min(0.01).to(device)
        self.actions = ((raw_actions.to(device) - self.action_mean) / self.action_std).contiguous()
        counts = lengths - span + 1
        episode = torch.arange(len(demos)).repeat_interleave(counts)
        ep_frame_start = (lengths + 1).cumsum(0) - (lengths + 1)
        ep_action_start = lengths.cumsum(0) - lengths
        offset = torch.cat([torch.arange(int(c)) for c in counts])
        frame_base = ep_frame_start[episode] + offset
        action_base = ep_action_start[episode] + offset
        self.frames_at = (frame_base[:, None] + torch.arange(history + 1) * chunk).to(device)
        self.actions_at = (action_base[:, None] + torch.arange(span)).to(device)

    def __len__(self):
        return len(self.frames_at)

    def batch(self, indices):
        frames = visual_input(self.pixels[self.frames_at[indices]])
        chunks = self.actions[self.actions_at[indices]].reshape(len(indices), self.history, 2 * self.chunk)
        padded = F.pad(chunks, (0, 0, 0, 1))
        return frames, padded


def build_lewm(chunk=STRIDE, history=LEWM_HISTORY):
    encoder = CLSEncoder(img_size=64, patch_size=8, embed_dim=192, depth=6, num_heads=6)
    return LeWM(
        encoder,
        action_dim=2 * chunk,
        embed_dim=192,
        history=history,
        depth=6,
        num_heads=8,
        head_dim=32,
        mlp_dim=768,
        proj_dim=768,
        dropout=0.1,
        lamb=0.09,
    )


def build_robojepa(encoder, action_dim=2):
    return RoboJEPA(
        embed_dim=encoder.dim,
        action_dim=action_dim,
        predictor_dim=192,
        depth=4,
        num_heads=4,
        window=8,
        rollout_steps=STRIDE,
        encoder=encoder,
        normalize_output=True,
    )


class LeWMController:
    def __init__(
        self,
        model,
        action_mean,
        action_std,
        *,
        horizon=5,
        num_samples=300,
        num_elites=30,
        iterations=30,
        execute=5,
        objective="final",
        context=1,
    ):
        self.model = model
        self.action_mean = action_mean.float()
        self.action_std = action_std.float()
        self.horizon = horizon
        self.num_samples = num_samples
        self.num_elites = num_elites
        self.iterations = iterations
        self.execute = execute
        self.objective = objective
        self.context = context

    def episode(self, goal, seed):
        device = goal.device
        generator = torch.Generator(device=device).manual_seed(seed)
        mean = self.action_mean.to(device)
        std = self.action_std.to(device)
        target = self.model.encode(visual_input(goal[:, None]))[:, 0]
        planner = CEM(
            horizon=self.horizon,
            action_dim=2 * STRIDE,
            num_samples=self.num_samples,
            num_elites=self.num_elites,
            iterations=self.iterations,
            objective=self.objective,
            keep_mean=True,
        )
        latents, taken, queue = [], [], []

        def act(pixels):
            z = self.model.encode(visual_input(pixels[:, None]))
            if self.context > 1:
                latents.append(z)
                del latents[: -self.context]
            if not queue:
                if self.context > 1 and len(latents) > 1:
                    ctx = torch.cat(latents, 1)
                    past = torch.stack(taken[len(taken) - len(latents) + 1 :], 1)
                else:
                    ctx = z
                    past = None
                blocks = planner(self.model, ctx, target, past_actions=past, generator=generator)
                queue.extend(blocks[:, : self.execute].unbind(1))
            block_z = queue.pop(0)
            phys = (block_z.unflatten(-1, (STRIDE, 2)) * std + mean).clamp(-1, 1)
            if self.context > 1:
                taken.append(((phys - mean) / std).flatten(-2))
                del taken[: -(self.context - 1)]
            return phys

        return act


@torch.no_grad()
def rank_lewm(world, samples, horizon, model, action_mean, action_std, device):
    plans, actual = zip(*(candidates(world, s, horizon, steps=STRIDE) for s in samples), strict=True)
    actions = torch.stack(plans).flatten(0, 1).to(device)
    actual = torch.stack(actual)
    count = world.batch_size
    mean = action_mean.to(device)
    std = action_std.to(device)
    t = horizon - STRIDE
    hist_times = [k for k in (t - 2 * STRIDE, t - STRIDE, t) if k >= 0]
    pixels = torch.stack([s["pixels"][[*hist_times, horizon]] for s in samples]).to(device)
    z = model.encode(visual_input(pixels))
    ctx = z[:, :-1].repeat_interleave(count, 0)
    goal = z[:, -1].repeat_interleave(count, 0)
    cand_block = ((actions - mean) / std).reshape(len(actions), 1, 2 * STRIDE)
    if len(hist_times) > 1:
        past_blocks = []
        for s in samples:
            blocks = [((s["actions"][k : k + STRIDE].to(device) - mean) / std).flatten() for k in hist_times[:-1]]
            past_blocks.append(torch.stack(blocks))
        past = torch.stack(past_blocks).repeat_interleave(count, 0)
        seq = torch.cat([past, cand_block], dim=1)
    else:
        seq = cand_block
    pred = model.predict(ctx, seq)[:, -1]
    cost = (pred - goal).square().mean(-1)
    return ranking_metrics(cost.cpu().view_as(actual), actual)


@torch.no_grad()
def probe_poses(model, name, train_cases, held_out_cases, device):
    def encode_split(cases):
        zs, ys = [], []
        for s in cases:
            px = s["pixels"][: PUSH_T_GOAL_STEP + 1 : STRIDE].to(device)
            st = s["states"][: PUSH_T_GOAL_STEP + 1 : STRIDE]
            if name == "robojepa":
                z = model.encode(px[:, None])[:, 0].flatten(1)
            else:
                z = model.encode(visual_input(px[:, None]))[:, 0]
            y = torch.cat([st[:, :4], st[:, 4:5].cos(), st[:, 4:5].sin()], dim=-1)
            zs.append(z.cpu().double())
            ys.append(y.double())
        return torch.cat(zs), torch.cat(ys), torch.cat([s["states"][: PUSH_T_GOAL_STEP + 1 : STRIDE, 4] for s in cases])

    x_tr, y_tr, _ = encode_split(train_cases)
    x_te, y_te, te_angles = encode_split(held_out_cases)
    xm, xs = x_tr.mean(0), x_tr.std(0).clamp_min(1e-6)
    x_tr, x_te = (x_tr - xm) / xs, (x_te - xm) / xs
    ym = y_tr.mean(0)
    n, d = x_tr.shape
    best = None
    for lam in (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0):
        if d > n:
            gram = x_tr @ x_tr.T / n + lam * torch.eye(n, dtype=torch.float64)
            pred = (x_te @ x_tr.T) @ torch.linalg.solve(gram, (y_tr - ym) / n) + ym
        else:
            gram = x_tr.T @ x_tr / n + lam * torch.eye(d, dtype=torch.float64)
            pred = x_te @ torch.linalg.solve(gram, x_tr.T @ (y_tr - ym) / n) + ym
        mse = (pred - y_te).square().mean(0)
        r2 = (1 - mse / y_te.var(0, unbiased=False).clamp_min(1e-8)).tolist()
        ang_pred = torch.atan2(pred[:, 5], pred[:, 4])
        ang_err = (
            torch.remainder(ang_pred - te_angles.double() + torch.pi, 2 * torch.pi)
            .sub(torch.pi)
            .abs()
            .mul(180 / torch.pi)
        )
        score = sum(r2) / len(r2)
        if best is None or score > best["mean_r2"]:
            best = {
                "model": name,
                "lambda": lam,
                "mean_r2": score,
                "r2": dict(zip(("px", "py", "bx", "by", "cos", "sin"), r2, strict=True)),
                "median_angle_deg": float(ang_err.median()),
            }
    return best


def fit_model(
    root, output, seed, name, device, *, updates=15000, encoder_updates=5000, batch_size=32, demos=500, starts=100
):
    torch.set_num_threads(2)
    enable_determinism()
    output.mkdir(exist_ok=True, parents=True)
    t0 = time.monotonic()
    train_set, seen, held_out = load_cases(root, demos, starts)
    warmup = max(1, updates // 10) if updates > 1 else 0
    schedule = "cosine" if updates > 1 else None
    if name == "lewam":
        data = training_windows(train_set, "B", device)
        controller, loss = train(
            "lewam",
            data,
            updates,
            control=True,
            seed=seed,
            schedule=schedule,
            warmup=warmup,
            batch_size=batch_size,
        )
        model = controller.model.eval()
        payload = {"model": model.state_dict()}
    elif name == "lewm":
        torch.manual_seed(seed)
        examples = [(s["pixels"], s["actions"]) for s in train_set]
        data = LeWMWindows(examples, device, chunk=STRIDE, history=LEWM_HISTORY)
        model = build_lewm(chunk=STRIDE, history=LEWM_HISTORY).to(device)
        rng = torch.Generator().manual_seed(seed)
        batches = torch.randint(len(data), (updates, batch_size), generator=rng).to(device)
        log = fit(
            model,
            batches,
            epochs=1,
            lr=5e-4,
            weight_decay=1e-3,
            inputs=data.batch,
            clip=1.0,
            schedule=schedule,
            warmup=warmup,
        )
        loss = log["loss"][-1]
        if not torch.isfinite(torch.tensor(log["loss"])).all():
            raise RuntimeError("Nonfinite LeWM loss")
        with torch.no_grad():
            spread = check_features(model.encode(data.batch(batches[0])[0])[:, 0])
            print(f"lewm_feature_std={spread:.6f}", flush=True)
        payload = {
            "model": model.state_dict(),
            "action_mean": data.action_mean.cpu(),
            "action_std": data.action_std.cpu(),
        }
    elif name == "robojepa":
        data = training_windows(train_set, "B", device)
        encoder = train_encoder(data, encoder_updates, seed=seed)
        torch.manual_seed(seed)
        model = build_robojepa(encoder, action_dim=2).to(device)
        encoded = torch.cat([model.encode(x[:, None])[:, 0] for x in data.pixels.split(64)])
        rng = torch.Generator().manual_seed(seed)
        batches = torch.randint(len(data.keys), (updates, batch_size), generator=rng).to(device)
        log = fit(
            model,
            batches,
            epochs=1,
            lr=5e-4,
            weight_decay=1e-3,
            inputs=lambda idx: (encoded[data.frames_at[idx]], data.actions[data.actions_at[idx]]),
            clip=1.0,
            schedule=schedule,
            warmup=warmup,
        )
        loss = log["loss"][-1]
        if not torch.isfinite(torch.tensor(log["loss"])).all():
            raise RuntimeError("Nonfinite RoboJEPA loss")
        payload = {"model": model.state_dict()}
    else:
        raise ValueError(f"Unknown model {name!r}")

    ckpt_path = output / f"{name}-{seed}.pt"
    torch.save(payload, ckpt_path)
    probe = probe_poses(model.eval(), name, seen, held_out, device)
    (output / f"probe-{name}-{seed}.json").write_text(json.dumps(probe, indent=2) + "\n")
    r2 = probe["r2"]
    print(
        f"model={name} seed={seed} loss={loss:.6f} "
        f"r2_p=({r2['px']:.3f},{r2['py']:.3f}) r2_b=({r2['bx']:.3f},{r2['by']:.3f}) "
        f"r2_ang=({r2['cos']:.3f},{r2['sin']:.3f}) med_ang={probe['median_angle_deg']:.1f}deg "
        f"elapsed={time.monotonic() - t0:.1f}s",
        flush=True,
    )
    return ckpt_path, probe


def load_trained(output, seed, name, actions, device):
    payload = torch.load(output / f"{name}-{seed}.pt", map_location="cpu", weights_only=True)
    if name == "lewam":
        model = build("lewam", actions, None, control=True, chunk=STRIDE)
        model.load_state_dict(payload["model"])
        return model.to(device).eval(), None, None
    if name == "lewm":
        model = build_lewm(chunk=STRIDE, history=LEWM_HISTORY)
        model.load_state_dict(payload["model"])
        return model.to(device).eval(), payload["action_mean"], payload["action_std"]
    if name == "robojepa":
        encoder = VideoTokens(video_encoder(), normalize=True)
        model = build_robojepa(encoder, action_dim=2)
        model.load_state_dict(payload["model"])
        return model.to(device).eval(), None, None
    raise ValueError(f"Unknown model {name!r}")


def completed_rows(path):
    if not path.exists():
        return [], set(), False
    with path.open() as file:
        raw = list(csv.DictReader(file))
    rows = [r for r in raw if None not in r and all(v is not None for v in r.values())]
    by_case = {}
    for row in rows:
        by_case.setdefault((row["split"], int(row["case"])), set()).add(row["policy"])
    complete = {key for key, policies in by_case.items() if policies == set(CONTROLLERS)}
    kept = [r for r in rows if (r["split"], int(r["case"])) in complete]
    return kept, complete, len(kept) != len(raw)


def evaluate_models(
    root,
    output,
    seed,
    device,
    *,
    batch=10,
    demos=500,
    starts=100,
    resume=False,
    lewam_samples=32,
    lewm_samples=300,
    lewm_elites=30,
    lewm_iters=30,
    lewm_mpc_iters=10,
    robo_h2_samples=32,
    robo_h2_elites=6,
    robo_h2_iters=3,
    robo_h5_samples=64,
    robo_h5_elites=12,
    robo_h5_iters=4,
):
    torch.set_num_threads(2)
    enable_determinism()
    t0 = time.monotonic()
    train_set, seen, held_out = load_cases(root, demos, starts)
    path = output / f"rollouts-{seed}.csv"
    kept, complete, dirty = completed_rows(path) if resume else ([], set(), False)
    pending = []
    dropped = set()
    for split, samples in (("held_out", held_out), ("train", seen)):
        for i in range(0, len(samples), batch):
            group = samples[i : i + batch]
            keys = [(split, case["seed"]) for case in group]
            if all(key in complete for key in keys):
                continue
            dropped.update(keys)
            pending.append((split, i, group))
    if dropped:
        before = len(kept)
        kept = [r for r in kept if (r["split"], int(r["case"])) not in dropped]
        dirty = dirty or len(kept) != before
    if resume and not pending:
        if dirty and kept:
            tmp = path.with_suffix(".csv.tmp")
            with tmp.open("w") as file:
                writer = csv.DictWriter(file, fieldnames=list(kept[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(kept)
            tmp.replace(path)
        return path
    actions = torch.cat([s["actions"] for s in train_set])
    lewam, _, _ = load_trained(output, seed, "lewam", actions, device)
    lewm, lewm_mean, lewm_std = load_trained(output, seed, "lewm", actions, device)
    robo, _, _ = load_trained(output, seed, "robojepa", actions, device)
    goal_steps = PUSH_T_GOAL_STEP // STRIDE
    controllers = {
        "lewam": Controller(lewam, 2, goal_steps),
        "lewam_best_of_32": Controller(
            lewam, 2, goal_steps, planner=LeWAMHorizonPlanner(num_samples=lewam_samples, refinement_steps=0)
        ),
        "lewam_gradient": Controller(
            lewam, 2, goal_steps, planner=LeWAMHorizonPlanner(num_samples=lewam_samples, refinement_steps=5)
        ),
        "lewm_cem": LeWMController(
            lewm,
            lewm_mean,
            lewm_std,
            horizon=goal_steps,
            num_samples=lewm_samples,
            num_elites=lewm_elites,
            iterations=lewm_iters,
            execute=goal_steps,
            objective="final",
            context=1,
        ),
        "lewm_mpc": LeWMController(
            lewm,
            lewm_mean,
            lewm_std,
            horizon=goal_steps,
            num_samples=lewm_samples,
            num_elites=lewm_elites,
            iterations=lewm_mpc_iters,
            execute=1,
            objective="path",
            context=LEWM_HISTORY,
        ),
        "robojepa_h2": Controller(
            robo,
            2,
            cem_horizon=2,
            cem_samples=robo_h2_samples,
            cem_elites=robo_h2_elites,
            cem_iterations=robo_h2_iters,
        ),
        "robojepa_h5": Controller(
            robo,
            2,
            cem_horizon=5,
            cem_samples=robo_h5_samples,
            cem_elites=robo_h5_elites,
            cem_iterations=robo_h5_iters,
            cem_objective="path",
        ),
    }
    if kept:
        tmp = path.with_suffix(".csv.tmp")
        with tmp.open("w") as file:
            writer = csv.DictWriter(file, fieldnames=list(kept[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(kept)
        tmp.replace(path)
    mode = "a" if kept else "w"
    with path.open(mode) as file, Dynamics(batch) as world, Dynamics(16) as simulator:
        writer = csv.DictWriter(file, fieldnames=list(kept[0]), lineterminator="\n") if kept else None
        for split, i, group in pending:
            lewam_rank, robo_rank = rank(simulator, group, PUSH_T_GOAL_STEP, (lewam, robo), device, probe_steps=STRIDE)
            lewm_rank = rank_lewm(simulator, group, PUSH_T_GOAL_STEP, lewm, lewm_mean, lewm_std, device)
            stats_by_family = {"lewam": lewam_rank, "lewm": lewm_rank, "robojepa": robo_rank}
            for name, policy in controllers.items():
                family = name.split("_")[0]
                stats = stats_by_family[family]
                results = play(world, group, PUSH_T_GOAL_STEP, policy, device)
                for j, (case, result) in enumerate(zip(group, results, strict=True)):
                    row = dict(
                        seed=seed,
                        split=split,
                        case=case["seed"],
                        start=digest(case["pixels"][0]),
                        goal=digest(case["pixels"][PUSH_T_GOAL_STEP]),
                        policy=name,
                        **result,
                        agreement=stats["pairwise_agreement"][j],
                        pairs=stats["valid_pairs"][j],
                    )
                    if writer is None:
                        writer = csv.DictWriter(file, fieldnames=row, lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(row)
            file.flush()
            print(
                f"seed={seed} split={split} starts={i + len(group)} elapsed={time.monotonic() - t0:.1f}s",
                flush=True,
            )
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("seed", type=int)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--train", choices=MODELS)
    mode.add_argument("--evaluate", action="store_true")
    parser.add_argument("--updates", type=int, default=15000)
    parser.add_argument("--encoder-updates", type=int, default=5000)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.train:
        fit_model(
            args.root,
            args.output,
            args.seed,
            args.train,
            args.device,
            updates=args.updates,
            encoder_updates=args.encoder_updates,
        )
    else:
        evaluate_models(args.root, args.output, args.seed, args.device, resume=args.resume)
