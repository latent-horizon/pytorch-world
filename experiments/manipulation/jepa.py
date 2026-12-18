import argparse
from pathlib import Path

import torch

from experiments.manipulation.control import Controller, check_features, visual_input
from experiments.manipulation.run import Windows, cases, digest, evaluate, save, train
from experiments.manipulation.tasks import CUBE, PUSH_T, PUSH_T_GOAL_STEP, TASKS, environment
from torch_world.masks import MultiBlock3DMask
from torch_world.models import VJEPA21, VJEPA21Encoder, VJEPA21Predictor
from torch_world.nn import VideoTokens
from torch_world.planning import LeWAMHorizonPlanner
from torch_world.utils import fit

POLICIES = ("lewam", "lewam_best_of_32", "lewam_gradient", "robojepa")
STRIDE = 5


def video_encoder():
    return VJEPA21Encoder(img_size=64, patch_size=8, embed_dim=192, depth=4, num_heads=4, num_frames=4, use_rope=True)


def train_encoder(data, updates, *, seed=0):
    torch.manual_seed(seed)
    device = data.pixels.device
    encoder = video_encoder()
    predictor = VJEPA21Predictor(encoder.grid, encoder.embed_dim, 96, depth=2, num_heads=4, use_rope=True)
    model = VJEPA21(encoder, predictor).to(device)
    mask = MultiBlock3DMask(encoder.grid, spatial_scale=(0.15, 0.25), temporal_scale=(0.5, 1.0), num_blocks=4)
    generator = torch.Generator().manual_seed(seed)
    batches = torch.randint(len(data.frames_at), (updates, 32), generator=generator).to(device)
    step_index = 0

    def inputs(indices):
        nonlocal step_index
        frames = data.pixels[data.frames_at[indices, :4]]
        context, target = mask(len(indices), generator)
        coeff = 0.5 * step_index / max(1, updates - 1) if updates > 1 else 0.5
        step_index += 1
        return visual_input(frames).transpose(1, 2), context, target, coeff

    losses = fit(
        model,
        batches,
        epochs=1,
        inputs=inputs,
        step=lambda: model.update_target(0.996),
        clip=1.0,
        schedule="cosine" if updates > 1 else None,
        warmup=max(1, updates // 10) if updates > 1 else 0,
    )["loss"]
    if not torch.isfinite(torch.tensor(losses)).all():
        raise RuntimeError("Nonfinite V-JEPA 2.1 loss")
    print(f"encoder_updates={updates} encoder_loss={losses[-1]:.5f}", flush=True)
    frozen = VideoTokens(model.target_encoder, normalize=True).to(device).requires_grad_(False).eval()
    with torch.no_grad():
        sample = data.pixels[data.frames_at[batches[0], 0]]
        spread = check_features(frozen(sample).flatten(1))
        print(f"encoder_feature_std={spread:.6f}", flush=True)
    return frozen


def run(task, demos=500, updates=5000, encoder_updates=2000, starts=100, device="cpu"):
    if min(demos, updates, encoder_updates, starts) < 1 or max(demos, starts) > 10000:
        raise ValueError("Invalid JEPA pilot budget")
    if task == CUBE and (demos % 5 or starts % 5):
        raise ValueError("OGBench requires equal counts for all five goals")
    torch.set_num_threads(2)
    with environment(task) as env:
        examples = [demo[:2] for _, demo in cases(env, demos, 0, training=True, min_actions=STRIDE)]
        train_hashes = {digest(images[0]) for images, _ in examples}
        data = Windows(examples, device, chunk=STRIDE)
        encoder = train_encoder(data, encoder_updates)
        robo, robo_loss = train("robojepa", data, updates, encoder, control=True)
        direct, lewam_loss = train("lewam", data, updates, control=True)
        print(f"step={updates} robojepa_loss={robo_loss:.5f} lewam_loss={lewam_loss:.5f}", flush=True)

        if task == PUSH_T:
            direct.goal_steps = PUSH_T_GOAL_STEP // STRIDE

        def planning(steps):
            planner = LeWAMHorizonPlanner(refinement_steps=steps)
            return Controller(direct.model, env.action_dim, direct.goal_steps, planner=planner)

        policies = dict(zip(POLICIES, (direct, planning(0), planning(5), robo), strict=True))
        return evaluate(env, task, policies, cases(env, starts, 20000), train_hashes, device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--demos", type=int, default=500)
    parser.add_argument("--updates", type=int, default=5000)
    parser.add_argument("--encoder-updates", type=int, default=2000)
    parser.add_argument("--starts", type=int, default=100)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    save(
        run(args.task, args.demos, args.updates, args.encoder_updates, args.starts, args.device), args.output, POLICIES
    )
