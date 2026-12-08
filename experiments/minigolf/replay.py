"""Animate a trained model playing a hole beside what it sees: one animation per (hole, method), first seed, first trial.

    python replay.py --holes straight dogleg spiral --methods sigreg

Left, the real game: each shot the planner chose, with the ball rolling. Right, the model's view of the same moment:

- the background is the model's goal cost, the latent distance between the frame with the ball at each spot and the
  goal image (darker is closer to the goal as the model sees it);
- small dots are where the model imagines the last CEM iteration's candidate shots end, colored by their planning
  cost (bright is cheaper);
- the ring is where it imagines the chosen shot ends, and the cross, after the shot, is where the ball really stopped.

A JEPA has no decoder, so imagined positions are read from predicted latents by a linear probe, fit on the model's
own predictions of held-out random shots. Writes ``figures/play_<hole>_<method>.webp`` (animated WebP).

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
SIZE, SUPER, HEADER, FOOTER, GAP = 360, 2, 40, 58, 14
INK, MUTED, BAR = (236, 239, 244), (150, 156, 168), (20, 23, 28)
CUP, CHOSEN, REAL, TRAIL = (90, 200, 255), (255, 255, 255), (90, 230, 140), (255, 255, 255)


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
    """``t`` in ``[0, 1]`` to RGB ``(..., 3)``: dark violet (0) through magenta and orange to pale yellow (1)."""
    stops = torch.tensor(
        [[0.04, 0.03, 0.15], [0.32, 0.07, 0.43], [0.68, 0.17, 0.45], [0.95, 0.45, 0.25], [0.99, 0.93, 0.62]]
    )
    t = t.clamp(0, 1) * (len(stops) - 1)
    i = t.floor().long().clamp(max=len(stops) - 2)
    f = (t - i)[..., None]
    return stops[i] * (1 - f) + stops[i + 1] * f


def rgb(color):
    return tuple(round(255 * c) for c in color.tolist())


def view_image(env, cost, blocked):
    """The cost map over the course, smoothly upsampled, with rails and water in slate: ``SIZE * SUPER`` square."""
    free = cost[~blocked]
    low, high = free.min(), free.quantile(0.95)
    t = ((cost - low) / (high - low)).clamp(0, 1)
    t = torch.where(blocked, t[~blocked].mean(), t)
    side, n = max(env.width, env.height), SIZE * SUPER
    h, w = round(env.height / side * n), round(env.width / side * n)
    smooth = torch.nn.functional.interpolate(t[None, None].cpu(), size=(h, w), mode="bicubic", align_corners=False)
    color = colormap(smooth[0, 0])
    wall = torch.nn.functional.interpolate(blocked[None, None].float().cpu(), size=(h, w), mode="nearest")[0, 0] > 0.5
    color[wall] = torch.tensor([0.17, 0.19, 0.23])
    canvas = torch.tensor([0.08, 0.09, 0.11]).repeat(n, n, 1)
    top, left = (n - h) // 2, (n - w) // 2
    canvas[top : top + h, left : left + w] = color
    return Image.fromarray((canvas * 255).round().byte().numpy())


def to_pixel(env, xy, scale=SUPER):
    side = max(env.width, env.height)
    offset = torch.tensor([(side - env.width) / 2, (side - env.height) / 2])
    return ((xy.cpu().float() + offset) / side * SIZE * scale).tolist()


def font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def ring(draw, x, y, r, color, width):
    draw.ellipse((x - r, y - r, x + r, y + r), outline=color, width=width)


def disc(draw, x, y, r, fill, outline=None):
    draw.ellipse((x - r, y - r, x + r, y + r), fill=fill, outline=outline, width=SUPER)


def cross(draw, x, y, r, color, width):
    draw.line((x - r, y - r, x + r, y + r), fill=color, width=width)
    draw.line((x - r, y + r, x + r, y - r), fill=color, width=width)


def legend(frame):
    """Symbols and the cost color bar under the two panels."""
    draw, s = ImageDraw.Draw(frame), SUPER
    y = (HEADER + SIZE + 20) * s
    x = 10 * s
    items = [
        (lambda x: disc(draw, x, y, 3 * s, rgb(colormap(torch.tensor(0.9)))), "imagined landing of a candidate shot"),
        (lambda x: ring(draw, x, y, 7 * s, CHOSEN, 2 * s), "chosen shot, imagined"),
        (lambda x: cross(draw, x, y, 6 * s, REAL, 3 * s), "where the ball stopped"),
        (lambda x: ring(draw, x, y, 7 * s, CUP, 2 * s), "cup"),
    ]
    for symbol, text in items:
        symbol(x + 8 * s)
        draw.text((x + 20 * s, y - 7 * s), text, fill=MUTED, font=font(12 * s))
        x += (30 + 6.6 * len(text)) * s
    y2 = (HEADER + SIZE + 42) * s
    draw.text((10 * s, y2 - 7 * s), "model's goal cost:", fill=MUTED, font=font(12 * s))
    x0, x1 = 130 * s, 330 * s
    for i in range(x1 - x0):
        draw.line((x0 + i, y2 - 5 * s, x0 + i, y2 + 5 * s), fill=rgb(colormap(torch.tensor(i / (x1 - x0)))))
    draw.text((x1 + 8 * s, y2 - 7 * s), "close to the goal ... far", fill=MUTED, font=font(12 * s))


def chrome(hole, shot, budget):
    """The frame's background, header and legend, ``SUPER`` times the final size."""
    s = SUPER
    frame = Image.new("RGB", ((2 * SIZE + GAP) * s, (HEADER + SIZE + FOOTER) * s), BAR)
    draw = ImageDraw.Draw(frame)
    draw.text((10 * s, 12 * s), "What happens", fill=INK, font=font(16 * s))
    draw.text(((SIZE + GAP + 10) * s, 12 * s), "What the model sees", fill=INK, font=font(16 * s))
    status = f"{hole} · shot {shot} of {budget}" if shot else f"{hole} · {budget} shots allowed"
    width = draw.textlength(status, font=font(13 * s))
    draw.text(((2 * SIZE + GAP - 10) * s - width, 14 * s), status, fill=MUTED, font=font(13 * s))
    legend(frame)
    return frame


def panel(env, base, game, view, trail, plan=None, landed=None):
    """One frame: the real game (left) and the model's view (right), each with the ball's trail so far."""
    s = SUPER
    frame = base.copy()
    frame.paste(game.resize((SIZE * s, SIZE * s), Image.LANCZOS), (0, HEADER * s))
    frame.paste(view, ((SIZE + GAP) * s, HEADER * s))
    draw = ImageDraw.Draw(frame)
    left, right = (0, HEADER * s), ((SIZE + GAP) * s, HEADER * s)
    points = [to_pixel(env, xy) for xy in trail]
    for dx, dy in (left, right):
        if len(points) > 1:
            draw.line([(x + dx, y + dy) for x, y in points], fill=TRAIL, width=s, joint="curve")
    dx, dy = right
    hx, hy = to_pixel(env, env.cup)
    ring(draw, hx + dx, hy + dy, 8 * s, CUP, 2 * s)
    if plan is not None:
        targets, costs, chosen, origin = plan
        order = costs.argsort(descending=True)
        rank = torch.empty_like(costs)
        rank[order] = torch.linspace(0, 1, len(costs))
        for (px, py), r in sorted(zip(to_pixel(env, targets), rank.tolist()), key=lambda item: item[1]):
            disc(draw, px + dx, py + dy, 2.5 * s, rgb(colormap(torch.tensor(0.45 + 0.55 * r))))
        ox, oy = to_pixel(env, origin)
        cx, cy = to_pixel(env, chosen)
        draw.line((ox + dx, oy + dy, cx + dx, cy + dy), fill=CHOSEN, width=s)
        ring(draw, cx + dx, cy + dy, 9 * s, CHOSEN, 2 * s)
    if landed is not None:
        lx, ly = to_pixel(env, landed)
        cross(draw, lx + dx, ly + dy, 7 * s, REAL, 3 * s)
    bx, by = points[-1]
    disc(draw, bx + dx, by + dy, 5 * s, "white", outline=(20, 20, 20))
    return frame.resize((2 * SIZE + GAP, HEADER + SIZE + FOOTER), Image.LANCZOS)


def replay(hole, method, runs, device):
    model = build(method)
    model.load_state_dict(torch.load(runs / hole / method / "seed0" / "model.pt", map_location="cpu"))
    model.to(device).eval()
    probe = fit_probe(model, hole, device)
    torch.manual_seed(0)
    env = make(hole, 1, device)
    env.render_size = SIZE * SUPER
    goal_image = env.render(env.goal)
    with torch.no_grad():
        goal = model.encode(goal_image[:, None])[:, 0]
    view = view_image(env, *cost_map(model, env, goal, per_cell=8))
    recorder = Recorder(model)
    cem = CEM(action_dim=2, bounds=(-1, 1), objective="path", **PLANNER)
    policy = evaluation.goal_policy(recorder, cem, goal_image, context=model.history)

    def game(state):
        return Image.fromarray((env.render_frame(state)[0].permute(1, 2, 0).clamp(0, 1) * 255).byte().cpu().numpy())

    budget = env.max_episode_steps
    frames, durations = [], []
    obs = env.reset(env.state.clone())
    frames.append(panel(env, chrome(hole, 0, budget), game(env.state), view, [env.state[0, :2]]))
    durations.append(1200)
    for shot_number in range(1, budget + 1):
        shot = policy(obs)
        context, actions, out = recorder.last
        with torch.no_grad():
            first = out[:, context]
            costs = (out[:, context:] - goal).square().mean(-1).mean(-1)
            mine = torch.cat([actions[:1, : context - 1], shot[:, None], actions[:1, context:]], 1)
            chosen = probe(recorder.model.rollout(out[:1, :context], mine)[:, context])[0]
        start = env.state.clone()
        plan = (probe(first).cpu(), costs.cpu(), chosen.cpu(), start[0, :2].cpu())
        base = chrome(hole, shot_number, budget)
        frames.append(panel(env, base, game(start), view, [start[0, :2]], plan))
        durations.append(1400)
        end, path = env.simulate(start, shot, path=True)
        steps = path[:, 0]
        moving = (steps[1:] - steps[:-1]).norm(dim=-1) > 1e-6
        last = int(moving.nonzero().max()) + 2 if moving.any() else 1
        steps = steps[:last]
        for i in range(2, len(steps) + 2, 2):
            now = steps[min(i, len(steps) - 1)]
            frames.append(panel(env, base, game(torch.cat([now, start[0, 2:]])[None]), view, steps[: i + 1], plan))
            durations.append(30)
        obs = env.step(shot)
        frames.append(panel(env, base, game(env.state), view, steps, plan, landed=end[0, :2]))
        durations.append(1600)
        if env.transition.done.all():
            break
    durations[-1] = 3000
    path = ROOT / "figures" / f"play_{hole}_{method}.webp"
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=durations, loop=0, quality=88, method=6)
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
