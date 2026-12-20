import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import to_rgb

from torch_world.envs import TwoRooms

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "paper" / "figures" / "hero"
LATENT_MAPS = ROOT / "experiments" / "regularizers" / "figures" / "latent_maps.json"

GREEN, ORANGE, BLUE, PINK = "#66c2a5", "#fc8d62", "#8da0cb", "#e78ac3"
INK = "#262626"
CM = 1 / 2.54

START = np.array([0.2, 0.26])
GOAL = np.array([0.8, 0.76])
WALL_X, WALL_HALF, DOOR_LOW, DOOR_HIGH = 0.5, 0.03, 0.4, 0.6
WALL_HEIGHT, RIM_HEIGHT = 0.2, 0.07
HORIZON, CANDIDATES = 9, 14

mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial"], "pdf.fonttype": 42})


def mix(color, other, amount):
    return np.asarray(to_rgb(color)) * (1 - amount) + np.asarray(to_rgb(other)) * amount


def path_distance(points, goal=GOAL):
    door = np.stack([np.full(17, WALL_X), np.linspace(DOOR_LOW + 0.03, DOOR_HIGH - 0.03, 17)], -1)
    same_side = np.sign(points[:, 0] - WALL_X) == np.sign(goal[0] - WALL_X)
    via_door = (np.linalg.norm(points[:, None] - door[None], axis=-1) + np.linalg.norm(door - goal, axis=-1)[None]).min(
        1
    )
    return np.where(same_side, np.linalg.norm(points - goal, axis=-1), via_door)


def shortest_path():
    waypoints = np.array([START, [WALL_X - 0.08, 0.5], [WALL_X + 0.08, 0.5], GOAL])
    lengths = np.r_[0, np.cumsum(np.linalg.norm(np.diff(waypoints, axis=0), axis=1))]
    along = np.linspace(0, lengths[-1], HORIZON + 1)
    return np.stack([np.interp(along, lengths, waypoints[:, axis]) for axis in range(2)], -1)


def rollouts(generator):
    env = TwoRooms(batch_size=CANDIDATES)
    env.reset(state=torch.tensor(START, dtype=torch.float32).expand(CANDIDATES, 2).clone())
    heading = torch.rand(CANDIDATES, generator=generator) * 2 * torch.pi
    states = [env.state.clone()]
    for _ in range(HORIZON):
        heading = heading + torch.randn(CANDIDATES, generator=generator) * 0.35
        env.step(torch.stack([heading.cos(), heading.sin()], -1))
        states.append(env.state.clone())
    candidates = torch.stack(states, 1).numpy()
    candidates[0] = shortest_path()
    return candidates


def world_cloud(generator):
    points, colors = [], []

    def add(xyz, base, shade=0.0):
        points.append(xyz)
        noise = generator.uniform(-0.035, 0.035, (len(xyz), 1))
        colors.append(np.clip(mix(base, "black", shade) + noise, 0, 1))

    grid = np.stack(np.meshgrid(np.linspace(0, 1, 72), np.linspace(0, 1, 72)), -1).reshape(-1, 2)
    floor = grid + generator.normal(0, 0.0025, grid.shape)
    floor = floor[
        ~((np.abs(floor[:, 0] - WALL_X) < WALL_HALF) & ((floor[:, 1] < DOOR_LOW) | (floor[:, 1] > DOOR_HIGH)))
    ]
    add(np.c_[floor, np.zeros(len(floor))], "#e9e6e1")

    for low, high in [(0, DOOR_LOW), (DOOR_HIGH, 1)]:
        for side, shade in [(-1, 0.08), (1, 0.22)]:
            n = int(2600 * (high - low))
            yz = np.c_[generator.uniform(low, high, n), generator.uniform(0, WALL_HEIGHT, n)]
            add(np.c_[np.full(n, WALL_X + side * WALL_HALF), yz], "#9aa3b5", shade)
        n = int(260 * (high - low))
        top = np.c_[generator.uniform(WALL_X - WALL_HALF, WALL_X + WALL_HALF, n), generator.uniform(low, high, n)]
        add(np.c_[top, np.full(n, WALL_HEIGHT)], "#7d879c")
        for end in [low, high]:
            if end in (0, 1):
                continue
            n = 60
            xz = np.c_[
                generator.uniform(WALL_X - WALL_HALF, WALL_X + WALL_HALF, n), generator.uniform(0, WALL_HEIGHT, n)
            ]
            add(np.c_[xz[:, 0], np.full(n, end), xz[:, 1]], "#8892a6")

    for axis, value, shade in [(0, 0.0, 0.12), (1, 1.0, 0.05), (0, 1.0, 0.25), (1, 0.0, 0.3)]:
        n = 700
        along = generator.uniform(0, 1, n)
        height = generator.uniform(0, RIM_HEIGHT, n)
        xyz = np.c_[np.full(n, value), along, height] if axis == 0 else np.c_[along, np.full(n, value), height]
        add(xyz, "#b9b4ab", shade)

    sphere = generator.normal(size=(900, 3))
    sphere /= np.linalg.norm(sphere, axis=1, keepdims=True)
    light = np.clip(sphere @ np.array([-0.4, -0.5, 0.75]), -1, 1)
    radius = 0.038
    agent = sphere * radius + np.array([*START, radius])
    points.append(agent)
    colors.append(np.array([mix(ORANGE, "black", 0.28 - 0.28 * (v + 1) / 2) for v in light]))

    angle = generator.uniform(0, 2 * np.pi, 500)
    ring = generator.uniform(0.028, 0.05, 500)
    disc = np.c_[GOAL[0] + ring * np.cos(angle), GOAL[1] + ring * np.sin(angle), np.full(500, 0.002)]
    add(disc, GREEN, 0.15)
    n = 260
    beam = np.c_[
        GOAL[0] + generator.normal(0, 0.006, n), GOAL[1] + generator.normal(0, 0.006, n), generator.uniform(0, 0.24, n)
    ]
    add(beam, GREEN, 0.25)
    return np.concatenate(points), np.concatenate(colors)


def style_3d(ax, elev, azim, aspect):
    ax.view_init(elev=elev, azim=azim)
    ax.set_box_aspect(aspect)
    ax.set_axis_off()
    ax.set_proj_type("persp", focal_length=0.55)
    ax.patch.set_alpha(0)


def figure_world(paths):
    generator = np.random.default_rng(3)
    points, colors = world_cloud(generator)
    fig = plt.figure(figsize=(5.0 * CM, 4.2 * CM))
    ax = fig.add_axes((-0.12, -0.16, 1.24, 1.34), projection="3d")
    style_3d(ax, 30, -60, (1, 1, 0.42))
    ax.scatter(*points.T, s=0.55, c=colors, linewidths=0, depthshade=False, rasterized=True)
    for index in range(1, len(paths)):
        ax.plot(
            paths[index, :, 0],
            paths[index, :, 1],
            np.full(HORIZON + 1, 0.004),
            color=mix(PINK, "black", 0.1),
            alpha=0.6,
            linewidth=0.55,
            solid_capstyle="round",
        )
    ax.plot(
        paths[0, :, 0],
        paths[0, :, 1],
        np.full(HORIZON + 1, 0.006),
        color=mix(PINK, "black", 0.35),
        linewidth=1.25,
        solid_capstyle="round",
    )
    ax.scatter(
        paths[0, 1:, 0],
        paths[0, 1:, 1],
        np.full(HORIZON, 0.006),
        s=3.2,
        color=mix(PINK, "black", 0.35),
        linewidths=0,
        depthshade=False,
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_zlim(0, 0.42)
    fig.savefig(OUT / "world.pdf", dpi=600, transparent=True)
    plt.close(fig)


def figure_latent(paths):
    maps = json.loads(LATENT_MAPS.read_text())["two_rooms"]
    states = np.asarray(maps["points"])
    pcs = np.asarray(maps["maps"]["slow_svreg"]["pcs"])
    height = path_distance(states)
    height = height / height.max()

    def lift(trajectory):
        nearest = np.linalg.norm(states[None] - trajectory[:, None], axis=-1).argmin(1)
        return np.c_[pcs[nearest], height[nearest]]

    left = states[:, 0] < WALL_X
    base = np.where(left[:, None], np.asarray(to_rgb(GREEN)), np.asarray(to_rgb(BLUE)))
    colors = np.clip(base * (0.72 + 0.4 * height[:, None]), 0, 1)

    fig = plt.figure(figsize=(5.0 * CM, 4.2 * CM))
    ax = fig.add_axes((-0.1, -0.12, 1.2, 1.28), projection="3d")
    style_3d(ax, 26, 38, (1, 1, 0.7))
    ax.scatter(
        pcs[:, 0], pcs[:, 1], height, s=1.6, c=colors, linewidths=0, alpha=0.9, depthshade=False, rasterized=True
    )
    floor = -0.22
    ax.scatter(
        pcs[:, 0],
        pcs[:, 1],
        np.full(len(pcs), floor),
        s=0.5,
        color="#e4e4e4",
        linewidths=0,
        depthshade=False,
        rasterized=True,
    )

    for index in range(1, len(paths)):
        lifted = lift(paths[index])
        ax.plot(*lifted.T, color=mix(PINK, "black", 0.1), alpha=0.6, linewidth=0.55)
    best = lift(paths[0])
    ax.plot(*best.T, color=mix(PINK, "black", 0.35), linewidth=1.25)
    ax.scatter(*best[1:].T, s=3.2, color=mix(PINK, "black", 0.35), linewidths=0, depthshade=False)

    start = lift(START[None])
    goal = lift(GOAL[None])
    ax.scatter(*start.T, s=26, color=ORANGE, edgecolors=INK, linewidths=0.5, depthshade=False, zorder=10)
    ax.scatter(*goal.T, s=46, marker="*", color=GREEN, edgecolors=INK, linewidths=0.5, depthshade=False, zorder=10)
    for point in (start[0], goal[0]):
        ax.plot([point[0]] * 2, [point[1]] * 2, [floor, point[2]], color=INK, linewidth=0.4, linestyle=(0, (1.5, 1.5)))
    ax.set_zlim(floor, 1.0)
    fig.savefig(OUT / "latent.pdf", dpi=600, transparent=True)
    plt.close(fig)


def observations(paths):
    env = TwoRooms(batch_size=1)
    frames = {
        "obs_t2": paths[0, 0] + np.array([-0.06, -0.05]),
        "obs_t1": paths[0, 0] + np.array([-0.03, -0.025]),
        "obs_t": paths[0, 0],
        "obs_goal": GOAL,
    }
    for name, state in frames.items():
        image = env.render(torch.tensor(state, dtype=torch.float32)[None])[0].permute(1, 2, 0).numpy()
        image = np.kron(image, np.ones((4, 4, 1)))
        plt.imsave(OUT / f"{name}.png", np.clip(image, 0, 1))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    paths = rollouts(torch.Generator().manual_seed(7))
    figure_world(paths)
    figure_latent(paths)
    observations(paths)
