"""Animated episodes of the manipulation tasks, from the trained models in ``runs/``.

    python replay.py                          # every task, the pixel-patch model
    python replay.py --tasks cube-single --method dinov2

For a task with a simulator it plays one closed-loop episode of the model planning with CEM, as ``run.py`` does, and
shows the goal image the model is given beside the camera frame it sees, both at 64 x 64. OGBench uses its first
evaluation goal and RoboCasa the first held-out kitchen. RoboDojo has no simulator here, so one animation shows the first
held-out demonstration of each of its tasks side by side. Writes ``figures/play_<task>_<method>.webp`` and
``figures/demo_robodojo.webp``, each with a ``.gif``.
"""

import argparse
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
PANEL, LABEL, EVERY = 256, 34, 5
INK, MUTED, GREEN, SURFACE = (32, 32, 32), (110, 110, 110), (0, 138, 23), (255, 255, 255)


def image(frame):
    """A ``(3, H, W)`` frame, uint8 or in [0, 1], as a ``PANEL``-pixel PIL image."""
    x = frame.float() / 255 if frame.dtype == torch.uint8 else frame.float()
    x = F.interpolate(x[None].cpu(), size=(PANEL, PANEL), mode="nearest" if x.shape[-1] < PANEL else "area")[0]
    return Image.fromarray((x.clamp(0, 1) * 255).byte().permute(1, 2, 0).numpy())


def compose(panels, caption, color=INK):
    canvas = Image.new("RGB", (PANEL * len(panels), PANEL + 2 * LABEL), SURFACE)
    draw, font = ImageDraw.Draw(canvas), ImageFont.load_default(size=16)
    for i, (title, frame) in enumerate(panels):
        canvas.paste(image(frame), (i * PANEL, LABEL))
        draw.text((i * PANEL + 8, 8), title, fill=MUTED, font=font)
    draw.text((8, PANEL + LABEL + 8), caption, fill=color, font=font)
    return canvas


def load(task, method, device):
    _, held_out, _ = data(task)
    model = build(method, held_out[0]["actions"].shape[-1]).to(device)
    state = torch.load(ROOT / "runs" / task / method / "seed0" / "model.pt", map_location=device)
    model.load_state_dict(state, strict=False)
    return model.eval(), held_out


def closed_loop(world, model, goal_image, act_dim, device, budget):
    goal = encode(model, goal_image[None, None], device)[:, 0]
    act = policy(model, act_dim, goal, device)
    frames, obs, success, step = [], world.render(), False, 0
    frames.append(compose([("goal image", goal_image), ("camera", obs[0])], "step 0"))
    while not bool(world.transition.done[0]) and step < budget:
        obs = world.step(act(obs))
        step += 1
        success |= bool(world.transition.success[0])
        if step % EVERY == 0:
            frames.append(compose([("goal image", goal_image), ("camera", obs[0])], f"step {step}"))
    outcome = f"reached the goal in {step} steps" if success else f"goal not reached after {step} steps"
    last = compose([("goal image", goal_image), ("camera", obs[0])], outcome, GREEN if success else INK)
    return frames + [last], success


def ogbench(task, method, device):
    from torch_world.envs import OGBench

    model, _ = load(task, method, device)
    world = OGBench(TASKS[task][1], task_id=1, batch_size=1)
    world.reset(seed=1001)
    frames, _ = closed_loop(world, model, world.goal[0], world.action_dim, device, world.max_episode_steps)
    world.close()
    return frames


def robocasa(task, method, device):
    from torch_world.datasets import load_robocasa_scene
    from torch_world.envs import RoboCasa

    model, held_out = load(task, method, device)
    world = RoboCasa(TASKS[task][1], split="pretrain", batch_size=1, size=SIZE, camera=ROBOCASA_CAMERA)
    world.reset(scenes=[load_robocasa_scene(robocasa_root(), robocasa_count() - HELD_OUT_DEMOS)])
    budget = int(1.5 * held_out[0]["actions"].shape[1])
    frames, _ = closed_loop(world, model, held_out[0]["observations"][0, -1], world.action_dim, device, budget)
    world.close()
    return frames


def demonstrations(tasks):
    """The first held-out demonstration of each RoboDojo task side by side, each holding its last frame once done."""
    videos = {task: data(task)[1][0]["observations"][0, ::EVERY] for task in tasks}
    length = max(len(v) for v in videos.values())
    return [
        compose([(task, v[min(t, len(v) - 1)]) for task, v in videos.items()], f"step {t * EVERY}")
        for t in range(length)
    ]


def save(frames, path):
    durations = [120] * (len(frames) - 1) + [2000]
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=durations, loop=0, quality=85, method=6)
    gif = [f.quantize(256, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE) for f in frames]
    gif[0].save(path.with_suffix(".gif"), save_all=True, append_images=gif[1:], duration=durations, loop=0)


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
