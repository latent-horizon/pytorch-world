"""Animated episodes of the manipulation tasks, from the trained models in ``runs/``.

    python replay.py                          # every task, the pixel-patch model
    python replay.py --tasks cube-single --method dinov2

For a task with a simulator it plays one closed-loop episode of the model planning with CEM, as ``run.py`` does: the
goal image beside the robot's camera. The camera renders at ``RENDER`` pixels for the animation, and the model gets the
frame and the goal resized to 64 x 64, as in training. OGBench uses its first evaluation goal and RoboCasa the first
held-out kitchen. RoboDojo has no simulator here, so one animation shows the first held-out demonstration of each of
its tasks side by side, read again from RoboDojo's dataset at ``RENDER`` pixels (set ``XPOLICYLAB``). Writes
``figures/play_<task>_<method>.webp``, drawn at twice its display size, and ``figures/demo_robodojo.webp``, each with a
``.gif`` at display size.
"""

import argparse
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from run import (
    ENCODERS,
    HELD_OUT_DEMOS,
    ROBOCASA_CAMERA,
    SIZE,
    TASKS,
    build,
    data,
    encode,
    policy,
    robocasa_count,
    robocasa_root,
)

ROOT = Path(__file__).parent
RENDER, EVERY, FRAMES = 384, 5, 60
OUT, CARD, GAP, PAD, CAPTION, RADIUS = 2, 320, 12, 14, 34, 8
BACKGROUND, INK, MUTED, GREEN = (15, 17, 21), (226, 230, 236), (128, 135, 148), (120, 220, 150)


def font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def picture(frame):
    """A ``(3, H, W)`` frame, uint8 or in [0, 1], as a card-sized PIL image."""
    x = frame.float() / 255 if frame.dtype == torch.uint8 else frame.float()
    side = CARD * OUT
    x = F.interpolate(x[None].cpu(), size=(side, side), mode="bicubic", align_corners=False)[0]
    return Image.fromarray((x.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).numpy())


def compose(cards, status="", status_color=MUTED):
    """Rounded cards side by side, each labelled underneath, and a status on the right of the last."""
    side, gap, pad = CARD * OUT, GAP * OUT, PAD * OUT
    width = len(cards) * side + (len(cards) - 1) * gap + 2 * pad
    canvas = Image.new("RGB", (width, side + pad + CAPTION * OUT), BACKGROUND)
    mask = Image.new("L", (side, side), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, side - 1, side - 1), RADIUS * OUT, fill=255)
    draw, label = ImageDraw.Draw(canvas), font(13 * OUT)
    y = pad + side + 9 * OUT
    for i, (title, frame) in enumerate(cards):
        x = pad + i * (side + gap)
        canvas.paste(picture(frame), (x, pad), mask)
        draw.text((x + 2 * OUT, y), title, fill=MUTED, font=label)
    right = pad + len(cards) * side + (len(cards) - 1) * gap - 2 * OUT
    draw.text((right - draw.textlength(status, font=label), y), status, fill=status_color, font=label)
    return canvas


def small(frames):
    """Frames ``(B, 3, H, W)``, uint8 or in [0, 1], in [0, 1] at the 64 x 64 the models were trained on."""
    x = frames.float() / 255 if frames.dtype == torch.uint8 else frames.float()
    return F.interpolate(x, size=(SIZE, SIZE), mode="area")


def load(task, method, device):
    _, held_out, _ = data(task)
    model = build(method, held_out[0]["actions"].shape[-1]).to(device)
    state = torch.load(ROOT / "runs" / task / method / "seed0" / "model.pt", map_location=device)
    model.load_state_dict(state, strict=False)
    return model.eval()


def closed_loop(world, model, goal_frame, budget, device):
    goal = encode(model, small(goal_frame[None])[:, None], device)[:, 0]
    act = policy(model, world.action_dim, goal, device)
    obs, success, step, frames = world.render(), False, 0, []

    def card(status, color=MUTED):
        frames.append(compose([("goal", goal_frame), ("robot", obs[0])], status, color))

    card(f"step 0 of {budget}")
    while not bool(world.transition.done[0]) and step < budget:
        obs = world.step(act(small(obs)))
        step += 1
        success |= bool(world.transition.success[0])
        if step % EVERY == 0:
            card(f"step {step} of {budget}")
    if success:
        card(f"reached in {step} steps", GREEN)
    else:
        card(f"not reached in {step} steps", INK)
    return frames


def ogbench(task, method, device):
    from torch_world.envs import OGBench

    model = load(task, method, device)
    world = OGBench(TASKS[task][1], task_id=1, batch_size=1, size=RENDER)
    world.reset(seed=1001)
    frames = closed_loop(world, model, world.goal[0], world.max_episode_steps, device)
    world.close()
    return frames


def robocasa(task, method, device):
    from torch_world.datasets import load_robocasa, load_robocasa_scene
    from torch_world.envs import RoboCasa

    model = load(task, method, device)
    episode = robocasa_count() - HELD_OUT_DEMOS
    demo = load_robocasa(robocasa_root(), episode, camera=ROBOCASA_CAMERA, size=RENDER)
    world = RoboCasa(TASKS[task][1], split="pretrain", batch_size=1, size=RENDER, camera=ROBOCASA_CAMERA)
    world.reset(scenes=[load_robocasa_scene(robocasa_root(), episode)])
    budget = int(1.5 * demo["actions"].shape[1])
    frames = closed_loop(world, model, demo["observations"][0, -1], budget, device)
    world.close()
    return frames


def demonstrations(tasks):
    """The first held-out demonstration of each RoboDojo task side by side, each holding its last frame once done."""
    from huggingface_hub import HfFileSystem

    from torch_world.datasets import load_robodojo

    sys.path.insert(0, os.environ["XPOLICYLAB"])
    fs, videos = HfFileSystem(), {}
    for task in tasks:
        pattern = f"datasets/RoboDojo-Benchmark/RoboDojo/data/RoboDojo/{TASKS[task][1]}/arx_x5/data/*.hdf5"
        files = sorted(fs.glob(pattern))
        with fs.open(files[len(files) - HELD_OUT_DEMOS], "rb", block_size=8 * 2**20) as file:
            videos[task] = load_robodojo(file, size=RENDER)["observations"][0, ::EVERY]
    length = max(len(v) for v in videos.values())
    return [
        compose([(task, v[min(t, len(v) - 1)]) for task, v in videos.items()], f"step {t * EVERY}")
        for t in range(length)
    ]


def save(frames, path):
    """At most ``FRAMES`` frames, evenly spaced, always ending on the last; the final one holds for 2.4 s."""
    keep = torch.linspace(0, len(frames) - 2, min(FRAMES, len(frames)) - 1).round().long().unique().tolist()
    frames = [frames[i] for i in keep] + frames[-1:]
    durations = [120] * (len(frames) - 1) + [2400]
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=durations, loop=0, quality=80, method=6)
    gif = [f.resize((f.width // OUT, f.height // OUT), Image.LANCZOS) for f in frames]
    gif = [f.quantize(128, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE) for f in gif]
    gif[0].save(
        path.with_suffix(".gif"), save_all=True, append_images=gif[1:], duration=durations, loop=0, optimize=True
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    parser.add_argument("--method", choices=ENCODERS, default="pixels")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    (ROOT / "figures").mkdir(exist_ok=True)
    for task in args.tasks:
        torch.manual_seed(0)
        play = {"ogbench": ogbench, "robocasa": robocasa}.get(TASKS[task][0])
        if play:
            frames = play(task, args.method, device)
            save(frames, ROOT / "figures" / f"play_{task}_{args.method}.webp")
            print(f"{task}: {len(frames)} frames", flush=True)
    robodojo = [task for task in args.tasks if TASKS[task][0] == "robodojo"]
    if robodojo:
        frames = demonstrations(robodojo)
        save(frames, ROOT / "figures" / "demo_robodojo.webp")
        print(f"robodojo demonstrations: {len(frames)} frames", flush=True)


if __name__ == "__main__":
    main()
