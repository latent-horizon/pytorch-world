"""Animate a trained model playing a hole beside what it sees: one animation per (hole, method), first seed, first trial.

    python replay.py --holes straight dogleg spiral --methods sigreg

Left, the real game: each shot the planner chose, with the ball rolling. Right, the model's view of the same moment:

- the background is the model's goal cost, the latent distance between the frame with the ball at each spot and the
  goal image; it glows where the model rates the ball close to the goal, with faint lines of equal cost;
- the cloud of amber dots is where the model imagines the last CEM iteration's candidate shots end;
- the amber ring is where it imagines the chosen shot ends, and the white cross, after the shot, is where the ball
  really stopped.

Third, the shot itself, the action ``(dx, dy)``: a dial of every shot the planner could play, direction from the
centre and power by distance (the outer ring is full power). Amber dots are the candidate shots of CEM's last iteration
and the arrow is the one it plays, also drawn from the ball on the game panel while the shot is aimed and rolling.

A JEPA has no decoder, so imagined positions are read from predicted latents by a linear probe, fit on the model's
own predictions of held-out random shots. Writes ``figures/play_<hole>_<method>.webp`` (animated WebP, drawn at
twice its display size for sharp screens) and a ``.gif`` at display size for sharing.

``--basins`` instead writes ``basins.csv``: for every hole, model and seed, how far the bottom of the model's cost
map (the resting spot it rates closest to the goal) lies from the cup, in cells.
"""

import argparse
import csv
import math
from pathlib import Path

import torch
from PIL import Image, ImageChops, ImageDraw, ImageFont
from run import HOLES, MODELS, PLANNER, SEEDS, build, data, in_context, make

from torch_world import evaluation
from torch_world.planning import CEM

ROOT = Path(__file__).parent
PANEL, PAD, GAP, CAPTION, RADIUS, SHOT = 340, 14, 12, 34, 10, 150
OUT, SUPER = 2, 2
S = OUT * SUPER
BACKGROUND, WALL, INK, MUTED = (15, 17, 21), (38, 42, 50), (226, 230, 236), (128, 135, 148)
CARD, GUIDE = (24, 27, 33), (60, 66, 78)
RAMP = ((22, 26, 33), (28, 62, 78), (52, 128, 138), (150, 228, 205))
AMBER, WHITE, GREEN = (255, 186, 84), (255, 255, 255), (120, 220, 150)
ROLL_FRAMES = 36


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


def ramp(closeness):
    """``closeness`` in ``[0, 1]`` to RGB in ``[0, 1]``, ``(..., 3)``: dark slate (far) through teal to pale mint."""
    stops = torch.tensor(RAMP, dtype=torch.float32) / 255
    t = closeness.clamp(0, 1) * (len(stops) - 1)
    i = t.floor().long().clamp(max=len(stops) - 2)
    f = (t - i)[..., None]
    return stops[i] * (1 - f) + stops[i + 1] * f


def blur(t, sigma):
    """Gaussian blur of a 2-D map ``t`` with ``sigma`` in samples."""
    x = torch.arange(-3 * math.ceil(sigma), 3 * math.ceil(sigma) + 1, dtype=torch.float32)
    k = torch.exp(-(x**2) / (2 * sigma**2))
    k = k / k.sum()
    pad = len(x) // 2
    t = torch.nn.functional.pad(t[None, None], (pad, pad, pad, pad), mode="replicate")
    t = torch.nn.functional.conv2d(t, k.view(1, 1, 1, -1))
    return torch.nn.functional.conv2d(t, k.view(1, 1, -1, 1))[0, 0]


def extent(env):
    """Width and height of a panel in drawing pixels: the course, its longer side ``PANEL * S``."""
    side = max(env.width, env.height)
    return round(env.width / side * PANEL * S), round(env.height / side * PANEL * S)


def view_image(env, cost, blocked):
    """The cost map over the course, smoothed, with lines of equal cost and rails and water in slate."""
    free = cost[~blocked]
    low, high = free.min(), free.quantile(0.9)
    t = ((cost - low) / (high - low)).clamp(0, 1)
    t = torch.where(blocked, t[~blocked].mean(), t).cpu()
    w, h = extent(env)
    smooth = torch.nn.functional.interpolate(blur(t, 2.0)[None, None], size=(h, w), mode="bicubic")[0, 0]
    closeness = (1 - smooth.clamp(0, 1)) ** 1.6
    color = ramp(closeness)
    level = (smooth.clamp(0, 1) * 6).floor()
    edge = torch.zeros_like(level, dtype=torch.bool)
    edge[1:] |= level[1:] != level[:-1]
    edge[:, 1:] |= level[:, 1:] != level[:, :-1]
    edge = torch.nn.functional.max_pool2d(edge[None, None].float(), 3, 1, 1)[0, 0] > 0
    color[edge] = color[edge] * 0.88 + 0.12
    wall = torch.nn.functional.interpolate(blocked[None, None].float().cpu(), size=(h, w), mode="nearest")[0, 0] > 0.5
    color[wall] = torch.tensor(WALL, dtype=torch.float32) / 255
    return Image.fromarray((color * 255).round().byte().numpy())


def to_pixel(env, xy):
    return (xy.cpu().float() / max(env.width, env.height) * PANEL * S).tolist()


def font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def ring(draw, x, y, r, color, width):
    draw.ellipse((x - r, y - r, x + r, y + r), outline=color, width=round(width))


def disc(draw, x, y, r, fill, outline=None, width=0):
    draw.ellipse((x - r, y - r, x + r, y + r), fill=fill, outline=outline, width=round(width))


def cross(draw, x, y, r, color, width):
    draw.line((x - r, y - r, x + r, y + r), fill=color, width=round(width))
    draw.line((x - r, y + r, x + r, y - r), fill=color, width=round(width))


def origins(width):
    """Top-left corners of the game panel and the model panel, in drawing pixels, for panels ``width`` wide."""
    return (PAD * S, PAD * S), (PAD * S + width + GAP * S, PAD * S)


def shot_dial(width, height):
    """Centre and radius of the shot panel's dial, in drawing pixels, beside two panels ``width`` x ``height``."""
    left = PAD * S + 2 * (width + GAP * S)
    radius = min(SHOT * S, height) / 2 - 12 * S
    return left + SHOT * S / 2, PAD * S + height / 2, radius


def effective(actions):
    """Shots ``(..., 2)`` as the simulator plays them: clipped to ``[-1, 1]``, power capped at 1."""
    a = actions.clamp(-1, 1)
    n = a.norm(dim=-1, keepdim=True)
    return a * n.clamp(max=1) / n.clamp_min(1e-9)


def backdrop(game, view):
    """The frame without marks: both panels with rounded corners and their captions, at ``S`` times the point size."""
    w, h = game.size
    frame = Image.new("RGB", (2 * w + (SHOT + 2 * PAD + 2 * GAP) * S, h + (PAD + CAPTION) * S), BACKGROUND)
    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, w - 1, h - 1), RADIUS * S, fill=255)
    (gx, gy), (vx, vy) = origins(w)
    frame.paste(game, (gx, gy), mask)
    frame.paste(view, (vx, vy), mask)
    draw = ImageDraw.Draw(frame)
    sx = vx + w + GAP * S
    draw.rounded_rectangle((sx, gy, sx + SHOT * S - 1, gy + h - 1), RADIUS * S, fill=CARD)
    cx, cy, r = shot_dial(w, h)
    for k in (0.5, 1.0):
        ring(draw, cx, cy, r * k, GUIDE, S if k < 1 else 1.5 * S)
    draw.line((cx - r, cy, cx + r, cy), fill=GUIDE, width=S)
    draw.line((cx, cy - r, cx, cy + r), fill=GUIDE, width=S)
    y = gy + h + 10 * S
    draw.text((sx + 2 * S, y), "the shot", fill=MUTED, font=font(13 * S))
    draw.text((gx + 2 * S, y), "the game", fill=MUTED, font=font(13 * S))
    draw.text((vx + 2 * S, y), "what the model sees", fill=MUTED, font=font(13 * S))
    bar_right, bar_width = vx + w - 2 * S, 64 * S
    far = draw.textlength("far", font=font(11 * S))
    x1 = bar_right - far - 6 * S
    x0 = x1 - bar_width
    for i in range(bar_width):
        closeness = torch.tensor(1 - i / bar_width) ** 1.6
        draw.line((x0 + i, y + 4 * S, x0 + i, y + 10 * S), fill=tuple(round(255 * c) for c in ramp(closeness).tolist()))
    draw.text((x1 + 6 * S, y + S), "far", fill=MUTED, font=font(11 * S))
    near = draw.textlength("goal", font=font(11 * S))
    draw.text((x0 - near - 6 * S, y + S), "goal", fill=MUTED, font=font(11 * S))
    return frame


def status(env, frame, text, color=MUTED):
    draw = ImageDraw.Draw(frame)
    w, h = extent(env)
    (gx, gy), _ = origins(w)
    width = draw.textlength(text, font=font(13 * S))
    draw.text((gx + w - 2 * S - width, gy + h + 10 * S), text, fill=color, font=font(13 * S))


def arrow(draw, x0, y0, x1, y1, color, width):
    draw.line((x0, y0, x1, y1), fill=color, width=round(width))
    angle, size = math.atan2(y1 - y0, x1 - x0), 4 * width
    tip = [(x1 + size * math.cos(angle + a), y1 + size * math.sin(angle + a)) for a in (2.6, -2.6)]
    draw.polygon([(x1, y1), *tip], fill=color)


def marks(env, frame, trail, origin=None, candidates=None, chosen=None, landed=None, options=None, shot=None):
    """Draws the trail on both panels; on the model panel the cup, the plan from ``origin`` and the landing; on the
    shot panel the candidate shots ``options`` ``(N, 2)`` and the chosen ``shot`` ``(2,)``, which the game panel also
    shows as an aim arrow from the ball, as long as its power."""
    overlay = Image.new("RGBA", frame.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    w, h = extent(env)
    (gx, gy), (vx, vy) = origins(w)
    dx0, dy0, r = shot_dial(w, h)
    if options is not None:
        for ax, ay in effective(options).tolist():
            disc(draw, dx0 + ax * r, dy0 + ay * r, 1.6 * S, (*AMBER, 90))
    if shot is not None:
        ax, ay = effective(shot).tolist()
        power = math.hypot(ax, ay)
        arrow(draw, dx0, dy0, dx0 + ax * r, dy0 + ay * r, (*AMBER, 255), 2 * S)
        text = f"power {power:.0%}"
        width = draw.textlength(text, font=font(13 * S))
        draw.text((dx0 + SHOT * S / 2 - 2 * S - width, gy + h + 10 * S), text, fill=(*INK, 255), font=font(13 * S))
        if origin is not None and landed is None:
            aim = Image.new("RGBA", frame.size, (0, 0, 0, 0))
            ox, oy = to_pixel(env, origin)
            reach = 0.18 * PANEL * S
            arrow(
                ImageDraw.Draw(aim), ox + gx, oy + gy, ox + gx + ax * reach, oy + gy + ay * reach, (*AMBER, 255), 2 * S
            )
            inside = Image.new("L", frame.size, 0)
            ImageDraw.Draw(inside).rounded_rectangle((gx, gy, gx + w - 1, gy + h - 1), RADIUS * S, fill=255)
            aim.putalpha(ImageChops.multiply(aim.getchannel("A"), inside))
            overlay = Image.alpha_composite(overlay, aim)
            draw = ImageDraw.Draw(overlay)
    points = [to_pixel(env, xy) for xy in trail]
    for dx, dy in ((gx, gy), (vx, vy)):
        if len(points) > 1:
            draw.line([(x + dx, y + dy) for x, y in points], fill=(*WHITE, 150), width=round(1.5 * S), joint="curve")
    cx, cy = to_pixel(env, env.cup)
    ring(draw, cx + vx, cy + vy, 7 * S, (*WHITE, 210), 1.5 * S)
    if candidates is not None:
        for px, py in to_pixel(env, candidates):
            disc(draw, px + vx, py + vy, 1.8 * S, (*AMBER, 110))
    if chosen is not None:
        (ox, oy), (px, py) = to_pixel(env, origin), to_pixel(env, chosen)
        draw.line((ox + vx, oy + vy, px + vx, py + vy), fill=(*AMBER, 170), width=round(1.2 * S))
        ring(draw, px + vx, py + vy, 8 * S, (*AMBER, 255), 2 * S)
    if landed is not None:
        lx, ly = to_pixel(env, landed)
        cross(draw, lx + vx, ly + vy, 5 * S, (*WHITE, 255), 2 * S)
    bx, by = points[-1]
    disc(draw, bx + vx, by + vy, 4.5 * S, (*WHITE, 255), outline=(*BACKGROUND, 255), width=1.2 * S)
    return Image.alpha_composite(frame.convert("RGBA"), overlay).convert("RGB")


def finish(frame):
    return frame.resize((frame.width // SUPER, frame.height // SUPER), Image.LANCZOS)


def replay(hole, method, runs, device):
    model = build(method)
    model.load_state_dict(torch.load(runs / hole / method / "seed0" / "model.pt", map_location="cpu"))
    model.to(device).eval()
    probe = fit_probe(model, hole, device)
    torch.manual_seed(0)
    env = make(hole, 1, device)
    env.render_size = PANEL * S
    goal_image = env.render(env.goal)
    with torch.no_grad():
        goal = model.encode(goal_image[:, None])[:, 0]
    view = view_image(env, *cost_map(model, env, goal, per_cell=8))
    recorder = Recorder(model)
    cem = CEM(action_dim=2, bounds=(-1, 1), objective="path", **PLANNER)
    policy = evaluation.goal_policy(recorder, cem, goal_image, context=model.history)

    def game(state):
        image = env.render_frame(state)[0].permute(1, 2, 0).clamp(0, 1) * 255
        image = Image.fromarray(image.byte().cpu().numpy()).resize((PANEL * S, PANEL * S), Image.LANCZOS)
        (w, h), n = extent(env), PANEL * S
        return image.crop(((n - w) // 2, (n - h) // 2, (n - w) // 2 + w, (n - h) // 2 + h))

    def frame(state, label, color=MUTED, **kw):
        image = marks(env, backdrop(game(state), view), **kw)
        status(env, image, label, color)
        return finish(image)

    budget = env.max_episode_steps
    frames, durations = [], []
    obs = env.reset(env.state.clone())
    played = env.state[:, :2].cpu()
    frames.append(frame(env.state, f"{hole} · {budget} shots", trail=played))
    durations.append(1000)
    for shot_number in range(1, budget + 1):
        shot = policy(obs)
        context, actions, out = recorder.last
        with torch.no_grad():
            mine = torch.cat([actions[:1, : context - 1], shot[:, None], actions[:1, context:]], 1)
            chosen = probe(recorder.model.rollout(out[:1, :context], mine)[:, context])[0].cpu()
            candidates = probe(out[:, context]).cpu()
            options = actions[:, context - 1].float().cpu()
        start = env.state.clone()
        origin = start[0, :2].cpu()
        label = f"{hole} · shot {shot_number} of {budget}"
        plan = {"trail": played, "origin": origin, "chosen": chosen, "shot": shot[0].float().cpu()}
        frames.append(frame(start, label, trail=played, candidates=candidates, options=options))
        durations.append(800)
        frames.append(frame(start, label, **plan, candidates=candidates, options=options))
        durations.append(1000)
        end, path = env.simulate(start, shot, path=True)
        steps = path[:, 0].cpu()
        moving = (steps[1:] - steps[:-1]).norm(dim=-1) > 1e-6
        steps = steps[: int(moving.nonzero().max()) + 2 if moving.any() else 1]
        stride = max(1, math.ceil(len(steps) / ROLL_FRAMES))
        for i in range(stride, len(steps), stride):
            now = torch.cat([steps[i].to(start.device), start[0, 2:]])[None]
            frames.append(frame(now, label, **plan | {"trail": torch.cat([played, steps[: i + 1]])}))
            durations.append(30)
        obs = env.step(shot)
        played = torch.cat([played, steps, env.state[:, :2].cpu()])
        frames.append(frame(env.state, label, **plan | {"trail": played}, landed=end[0, :2]))
        durations.append(1300)
        if env.transition.done.all():
            break
    holed = bool(env.transition.success[0])
    outcome = f"{hole} · holed in {shot_number}" if holed else f"{hole} · not holed"
    frames.append(frame(env.state, outcome, GREEN if holed else MUTED, trail=played))
    durations.append(2600)
    path = ROOT / "figures" / f"play_{hole}_{method}.webp"
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=durations, loop=0, quality=90, method=6)
    gif = [f.resize((f.width // OUT, f.height // OUT), Image.LANCZOS) for f in frames]
    gif = [f.quantize(256, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE) for f in gif]
    gif[0].save(
        path.with_suffix(".gif"), save_all=True, append_images=gif[1:], duration=durations, loop=0, optimize=True
    )
    return holed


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
    parser.add_argument("--basins", action="store_true", help="write basins.csv instead of animations")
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
