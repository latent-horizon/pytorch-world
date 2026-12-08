"""Animate a trained model playing a hole beside what it sees: one GIF per (hole, method), first seed, first trial.

    python replay.py --holes straight dogleg spiral --methods sigreg

Left, the real game: each shot the planner chose, with the ball rolling. Right, the model's view of the same moment:

- the background is the model's goal cost, the latent distance between the frame with the ball at each spot and the
  goal image (darker is closer to the goal as the model sees it);
- small dots are where the model imagines the last CEM iteration's candidate shots end, colored by their planning
  cost (bright is cheaper);
- the ring is where it imagines the chosen shot ends, and the cross, after the shot, is where the ball really stopped.

A JEPA has no decoder, so imagined positions are read from predicted latents by a linear probe, fit on the model's
own predictions of held-out random shots. Writes ``figures/play_<hole>_<method>.gif``.

``--basins`` instead writes ``basins.csv``: for every hole, model and seed, how far the bottom of the model's cost
map (the resting spot it rates closest to the goal) lies from the cup, in cells.
"""

import argparse
import csv
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont
from run import HOLES, MODELS, PLANNER, SEEDS, build, data, in_context, make

from torch_world import evaluation
from torch_world.planning import CEM

ROOT = Path(__file__).parent
SIZE = 256
LEGEND = (
    "Model's view: darker = closer to the goal image in latent space; blue ring = the cup.",
    "Dots = imagined landings of candidate shots; white ring = the chosen shot, imagined;",
    "green cross = where the ball really stopped.",
)


class Recorder:
    """``model`` that keeps the actions and latents of its last ``rollout``, the planner's final CEM iteration."""

    def __init__(self, model):
        self.model, self.history, self.last = model, model.history, None

    def __getattr__(self, name):
        return getattr(self.model, name)

    def rollout(self, z, actions, **cond):
        out = self.model.rollout(z, actions, **cond)
        self.last = (z.size(1), actions, out)
        return out


def fit_probe(model, hole, device):
    """A linear map from predicted latents to ball positions ``(x, y)``: ``probe(z) -> (N, 2)``."""
    held_out = data(hole, 512, 9, torch.Generator().manual_seed(2), device)
    belief = in_context(model, held_out, device).flatten(0, 1)
    states = held_out["states"][:, model.history :].flatten(0, 1).to(device)
    x = torch.cat([belief, torch.ones_like(belief[:, :1])], 1)
    w = torch.linalg.lstsq(x, states[:, :2]).solution
    return lambda z: torch.cat([z, torch.ones_like(z[:, :1])], 1) @ w


@torch.no_grad()
def cost_map(model, env, goal, per_cell=4):
    """Latent cost to ``goal`` of the ball resting at each point of a grid, ``(H * per_cell, W * per_cell)``."""
    u = (torch.arange(env.width * per_cell, device=env.device) + 0.5) / per_cell
    v = (torch.arange(env.height * per_cell, device=env.device) + 0.5) / per_cell
    xy = torch.stack(torch.meshgrid(u, v, indexing="xy"), -1).reshape(-1, 2)
    states = torch.cat([xy, xy.new_zeros(len(xy), 1)], 1)
    z = torch.cat([model.encode(f[:, None])[:, 0] for f in env.render(states).split(1024)])
    cost = (z - goal).square().mean(-1).view(len(v), len(u))
    x, y = env._cell(xy)
    blocked = (env._solid[y, x] | env._water[y, x]).view(len(v), len(u))
    return cost, blocked


def colormap(t):
    """``t`` in ``[0, 1]`` to RGB ``(..., 3)``: dark violet (0) through orange to pale yellow (1)."""
    stops = torch.tensor([[0.05, 0.03, 0.18], [0.45, 0.10, 0.45], [0.90, 0.35, 0.20], [0.99, 0.95, 0.65]])
    t = t.clamp(0, 1) * (len(stops) - 1)
    i = t.floor().long().clamp(max=len(stops) - 2)
    f = (t - i)[..., None]
    return stops[i] * (1 - f) + stops[i + 1] * f


def view_image(env, cost, blocked):
    """The cost map drawn over the course frame, ``SIZE`` pixels square, as a PIL image."""
    low, high = cost[~blocked].min(), cost[~blocked].quantile(0.95)
    rgb = colormap(((cost - low) / (high - low)).cpu())
    rgb[blocked.cpu()] = torch.tensor([0.16, 0.16, 0.18])
    side = max(env.width, env.height)
    canvas = torch.full((3, side * 64, side * 64), 0.16)
    h, w = env.height * 64, env.width * 64
    top, left = (side * 64 - h) // 2, (side * 64 - w) // 2
    canvas[:, top : top + h, left : left + w] = torch.nn.functional.interpolate(
        rgb.permute(2, 0, 1)[None], size=(h, w), mode="nearest"
    )[0]
    image = Image.fromarray((canvas.permute(1, 2, 0) * 255).byte().numpy()).resize((SIZE, SIZE), Image.BILINEAR)
    return image


def to_pixel(env, xy):
    side = max(env.width, env.height)
    offset = torch.tensor([(side - env.width) / 2, (side - env.height) / 2])
    return ((xy.cpu() + offset) / side * SIZE).tolist()


def font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def panel(env, state, background, plan=None, landed=None):
    """One frame: the real game left, the model's view right, with titles."""
    game = Image.fromarray((env.render_frame(state)[0].permute(1, 2, 0).clamp(0, 1) * 255).byte().cpu().numpy())
    view = background.copy()
    draw = ImageDraw.Draw(view)
    hx, hy = to_pixel(env, env.cup)
    draw.ellipse((hx - 6, hy - 6, hx + 6, hy + 6), outline=(80, 200, 255), width=2)
    bx, by = to_pixel(env, state[0, :2])
    draw.ellipse((bx - 5, by - 5, bx + 5, by + 5), fill="white", outline="black")
    if plan is not None:
        points, costs, chosen = plan
        order = costs.argsort(descending=True)
        rank = torch.empty_like(costs)
        rank[order] = torch.linspace(0, 1, len(costs))
        for (px, py), r in zip(to_pixel(env, points), rank.tolist()):
            color = tuple(int(255 * c) for c in colormap(torch.tensor(0.35 + 0.65 * r)).tolist())
            draw.ellipse((px - 2, py - 2, px + 2, py + 2), fill=color)
        cx, cy = to_pixel(env, chosen)
        draw.line((bx, by, cx, cy), fill="white", width=1)
        draw.ellipse((cx - 7, cy - 7, cx + 7, cy + 7), outline="white", width=2)
    if landed is not None:
        lx, ly = to_pixel(env, landed)
        draw.line((lx - 6, ly - 6, lx + 6, ly + 6), fill=(80, 220, 120), width=3)
        draw.line((lx - 6, ly + 6, lx + 6, ly - 6), fill=(80, 220, 120), width=3)
    frame = Image.new("RGB", (2 * SIZE + 12, SIZE + 78), "white")
    frame.paste(game.resize((SIZE, SIZE)), (0, 26))
    frame.paste(view, (SIZE + 12, 26))
    title = ImageDraw.Draw(frame)
    title.text((4, 5), "What happens", fill="black", font=font(15))
    title.text((SIZE + 16, 5), "What the model sees", fill="black", font=font(15))
    for row, text in enumerate(LEGEND):
        title.text((4, SIZE + 30 + 15 * row), text, fill=(90, 90, 90), font=font(12))
    return frame


def replay(hole, method, runs, device):
    model = build(method)
    model.load_state_dict(torch.load(runs / hole / method / "seed0" / "model.pt", map_location="cpu"))
    model.to(device).eval()
    probe = fit_probe(model, hole, device)
    torch.manual_seed(0)
    env = make(hole, 1, device)
    env.render_size = SIZE
    goal_image = env.render(env.goal)
    with torch.no_grad():
        goal = model.encode(goal_image[:, None])[:, 0]
    background = view_image(env, *cost_map(model, env, goal))
    recorder = Recorder(model)
    cem = CEM(action_dim=2, bounds=(-1, 1), objective="path", **PLANNER)
    policy = evaluation.goal_policy(recorder, cem, goal_image, context=model.history)

    frames, obs = [], env.reset(env.state.clone())
    frames += [panel(env, env.state, background)] * 8
    for _ in range(env.max_episode_steps):
        shot = policy(obs)
        context, actions, out = recorder.last
        with torch.no_grad():
            first = out[:, context]
            costs = (out[:, context:] - goal).square().mean(-1).mean(-1)
            mine = torch.cat([actions[:1, : context - 1], shot[:, None], actions[:1, context:]], 1)
            chosen = probe(recorder.model.rollout(out[:1, :context], mine)[:, context])[0]
        plan = (probe(first).cpu(), costs.cpu(), chosen.cpu())
        start = env.state.clone()
        end, path = env.simulate(start, shot, path=True)
        frames += [panel(env, start, background, plan)] * 12
        for xy in path[::4, 0]:
            frames.append(panel(env, torch.cat([xy, start[0, 2:]])[None], background, plan))
        obs = env.step(shot)
        frames += [panel(env, env.state, background, plan, landed=end[0, :2])] * 14
        if env.transition.done.all():
            break
    frames += [frames[-1]] * 20
    path = ROOT / "figures" / f"play_{hole}_{method}.gif"
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=50, loop=0, optimize=True)
    return bool(env.transition.success[0])


def basins(runs, device):
    rows = []
    for hole in HOLES:
        env = make(hole, 1, device)
        per_cell = 4
        for method in MODELS:
            for seed in SEEDS:
                model = build(method)
                model.load_state_dict(torch.load(runs / hole / method / f"seed{seed}" / "model.pt", map_location="cpu"))
                model.to(device).eval()
                with torch.no_grad():
                    goal = model.encode(env.render(env.goal)[:, None])[:, 0]
                cost, blocked = cost_map(model, env, goal, per_cell)
                cost[blocked] = float("inf")
                row, col = divmod(int(cost.argmin()), cost.size(1))
                spot = (torch.tensor([col, row], device=device) + 0.5) / per_cell
                offset = (spot - env.cup).norm().item()
                rows.append({"hole": hole, "method": method, "seed": seed, "offset_cells": round(offset, 3)})
                print(hole, method, seed, round(offset, 2), flush=True)
    with (ROOT / "basins.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--holes", nargs="+", choices=HOLES, default=["straight", "dogleg", "spiral"])
    parser.add_argument("--methods", nargs="+", choices=list(MODELS), default=["sigreg"])
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument("--basins", action="store_true", help="write basins.csv instead of GIFs")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.basins:
        return basins(args.runs, device)
    (ROOT / "figures").mkdir(exist_ok=True)
    for hole in args.holes:
        for method in args.methods:
            print(hole, method, "holed" if replay(hole, method, args.runs, device) else "missed", flush=True)


if __name__ == "__main__":
    main()
