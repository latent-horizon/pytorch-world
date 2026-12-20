import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import mujoco
import numpy as np
import torch
from matplotlib.colors import to_rgb

from torch_world.envs import TwoRooms

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "paper" / "figures" / "hero"
LATENT_MAPS = ROOT / "experiments" / "regularizers" / "figures" / "latent_maps.json"

GREEN, ORANGE, BLUE, PINK, TAN = "#66c2a5", "#fc8d62", "#8da0cb", "#e78ac3", "#e5c494"
WALL = "#b7bfce"
INK = "#262626"
CM = 1 / 2.54

START = np.array([0.2, 0.26])
GOAL = np.array([0.8, 0.76])
WALL_X, DOOR_LOW, DOOR_HIGH = 0.5, 0.4, 0.6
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


SIZE = np.array([4.2, 2.6])
WALL_THICK, WALL_TALL, RIM_TALL = 0.12, 0.55, 0.26
FURNITURE = [
    ("sofa", (0.95, 2.22, 0.22), (0.62, 0.26, 0.22), TAN),
    ("cushion", (0.95, 2.43, 0.47), (0.62, 0.06, 0.16), TAN),
    ("cabinet", (3.45, 0.5, 0.2), (0.34, 0.22, 0.2), "#c7b9a5"),
    ("shelf", (4.02, 1.55, 0.42), (0.1, 0.34, 0.42), "#aab3c5"),
]


def to_room(points):
    return np.asarray(points) * SIZE


def yaw_quat(angle):
    return np.array([np.cos(angle / 2), 0, 0, np.sin(angle / 2)])


def box(body, name, center, half, rgba):
    geom = body.add_geom()
    geom.name = name
    geom.type = mujoco.mjtGeom.mjGEOM_BOX
    geom.pos = list(center)
    geom.size = list(half)
    geom.rgba = list(rgba)


def walls():
    door_low, door_high = DOOR_LOW * SIZE[1], DOOR_HIGH * SIZE[1]
    x, half = WALL_X * SIZE[0], WALL_THICK / 2
    pieces = [
        ("wall_a", (x, door_low / 2, WALL_TALL / 2), (half, door_low / 2, WALL_TALL / 2)),
        ("wall_b", (x, (door_high + SIZE[1]) / 2, WALL_TALL / 2), (half, (SIZE[1] - door_high) / 2, WALL_TALL / 2)),
        ("rim_w", (-half, SIZE[1] / 2, RIM_TALL / 2), (half, SIZE[1] / 2 + 2 * half, RIM_TALL / 2)),
        ("rim_e", (SIZE[0] + half, SIZE[1] / 2, RIM_TALL / 2), (half, SIZE[1] / 2 + 2 * half, RIM_TALL / 2)),
        ("rim_s", (SIZE[0] / 2, -half, RIM_TALL / 2), (SIZE[0] / 2, half, RIM_TALL / 2)),
        ("rim_n", (SIZE[0] / 2, SIZE[1] + half, RIM_TALL / 2), (SIZE[0] / 2, half, RIM_TALL / 2)),
    ]
    return pieces


def build_scene():
    from robot_descriptions import go2_mj_description

    spec = mujoco.MjSpec.from_file(go2_mj_description.MJCF_PATH)
    spec.visual.headlight.ambient = [0.45, 0.45, 0.45]
    spec.visual.headlight.diffuse = [0.5, 0.5, 0.5]
    sky = spec.add_texture()
    sky.name = "sky"
    sky.type = mujoco.mjtTexture.mjTEXTURE_SKYBOX
    sky.builtin = mujoco.mjtBuiltin.mjBUILTIN_GRADIENT
    sky.rgb1 = [0.97, 0.97, 0.98]
    sky.rgb2 = [0.86, 0.88, 0.92]
    sky.width = 256
    sky.height = 1536
    world = spec.worldbody
    light = world.add_light()
    light.pos = [SIZE[0] / 2, SIZE[1] / 2, 3.0]
    light.dir = [0.2, 0.3, -1.0]
    light.diffuse = [0.55, 0.55, 0.55]
    light.castshadow = False
    floor = world.add_geom()
    floor.name = "floor"
    floor.type = mujoco.mjtGeom.mjGEOM_BOX
    floor.pos = [SIZE[0] / 2, SIZE[1] / 2, -0.01]
    floor.size = [SIZE[0] / 2, SIZE[1] / 2, 0.01]
    floor.rgba = [*to_rgb("#ebe7e1"), 1]
    for name, center, half in walls():
        box(world, name, center, half, [*to_rgb(WALL), 1])
    for name, center, half, color in FURNITURE:
        box(world, name, center, half, [*to_rgb(color), 1])
    goal = to_room(GOAL)
    marker = world.add_geom()
    marker.name = "goal"
    marker.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    marker.pos = [goal[0], goal[1], 0.004]
    marker.size = [0.12, 0.004, 0]
    marker.rgba = [*to_rgb(GREEN), 1]
    camera = spec.body("base").add_camera()
    camera.name = "head"
    camera.pos = [0.37, 0, 0.07]
    camera.fovy = 80
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]], dtype=float).reshape(-1).copy())
    camera.quat = list(quat)
    model = spec.compile()
    return model, mujoco.MjData(model)


def triangle_samples(vertices, faces, count, generator):
    a, b, c = (vertices[faces[:, i]] for i in range(3))
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    chosen = generator.choice(len(faces), count, p=area / area.sum())
    u, v = generator.uniform(size=(2, count))
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    normals = np.cross(b - a, c - a)[chosen]
    normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-9
    return a[chosen] + u[:, None] * (b - a)[chosen] + v[:, None] * (c - a)[chosen], normals


def box_samples(center, half, density, generator, skip_bottom=True):
    points, normals = [], []
    for axis in range(3):
        for sign in (-1, 1):
            if skip_bottom and axis == 2 and sign == -1:
                continue
            others = [i for i in range(3) if i != axis]
            area = 4 * half[others[0]] * half[others[1]]
            n = max(int(area * density), 12)
            face = np.zeros((n, 3))
            face[:, axis] = sign * half[axis]
            for other in others:
                face[:, other] = generator.uniform(-half[other], half[other], n)
            normal = np.zeros((n, 3))
            normal[:, axis] = sign
            points.append(face + center)
            normals.append(normal)
    return np.concatenate(points), np.concatenate(normals)


LIGHT = np.array([-0.35, -0.55, 0.76])


def shaded(color, normals, generator, strength=0.38):
    light = np.clip(np.abs(normals @ LIGHT), 0, 1)[:, None]
    base = np.asarray(to_rgb(color)) * (1 - strength + strength * light)
    return np.clip(base + generator.uniform(-0.03, 0.03, (len(normals), 1)), 0, 1)


def robot_cloud(model, data, qpos, generator, count=5200):
    data.qpos[:] = qpos
    mujoco.mj_forward(model, data)
    points, colors = [], []
    visual = [g for g in range(model.ngeom) if model.geom_group[g] == 2 and model.geom_dataid[g] >= 0]
    areas = []
    for g in visual:
        mesh = model.geom_dataid[g]
        start, n = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        fstart, fn = model.mesh_faceadr[mesh], model.mesh_facenum[mesh]
        vertices = model.mesh_vert[start : start + n] @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g]
        faces = model.mesh_face[fstart : fstart + fn]
        a, b, c = (vertices[faces[:, i]] for i in range(3))
        areas.append((g, vertices, faces, 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1).sum()))
    total = sum(area for *_, area in areas)
    for g, vertices, faces, area in areas:
        samples, normals = triangle_samples(vertices, faces, max(int(count * area / total), 20), generator)
        rgba = model.mat_rgba[model.geom_matid[g]] if model.geom_matid[g] >= 0 else model.geom_rgba[g]
        color = np.clip(rgba[:3] * 0.85 + 0.08, 0, 1) if rgba[:3].sum() > 0.3 else np.array([0.2, 0.21, 0.23])
        points.append(samples)
        colors.append(shaded(color, normals, generator, 0.55))
    return np.concatenate(points), np.concatenate(colors)


def world_cloud(model, data, robots, generator):
    points, colors = [], []

    def add(xyz, rgb):
        points.append(xyz)
        colors.append(rgb)

    grid = np.stack(np.meshgrid(np.arange(0, SIZE[0], 0.045), np.arange(0, SIZE[1], 0.045)), -1).reshape(-1, 2)
    grid = grid + generator.normal(0, 0.006, grid.shape)
    floor_rgb = np.clip(np.asarray(to_rgb("#e6e2db")) + generator.uniform(-0.035, 0.035, (len(grid), 1)), 0, 1)
    add(np.c_[grid, np.zeros(len(grid))], floor_rgb)
    for _, center, half in walls():
        xyz, normals = box_samples(np.array(center), np.array(half), 5200, generator)
        add(xyz, shaded(WALL, normals, generator))
    for _, center, half, color in FURNITURE:
        xyz, normals = box_samples(np.array(center), np.array(half), 7000, generator)
        add(xyz, shaded(color, normals, generator))
    goal = to_room(GOAL)
    angle = generator.uniform(0, 2 * np.pi, 700)
    radius = generator.uniform(0.07, 0.13, 700)
    add(
        np.c_[goal[0] + radius * np.cos(angle), goal[1] + radius * np.sin(angle), np.full(700, 0.006)],
        shaded(GREEN, np.tile([0, 0, 1.0], (700, 1)), generator),
    )
    for qpos, alpha in robots:
        xyz, rgb = robot_cloud(model, data, qpos, generator)
        add(xyz, np.clip(rgb * alpha + (1 - alpha), 0, 1))
    return np.concatenate(points), np.concatenate(colors)


def style_3d(ax, elev, azim, aspect):
    ax.view_init(elev=elev, azim=azim)
    ax.set_box_aspect(aspect)
    ax.set_axis_off()
    ax.set_proj_type("persp", focal_length=0.55)
    ax.patch.set_alpha(0)


def headings(path):
    steps = np.diff(path, axis=0)
    angles = np.arctan2(steps[:, 1], steps[:, 0])
    return np.r_[angles, angles[-1]]


def robot_poses(path):
    room = to_room(path)
    angle = headings(room)
    return room, angle


def figure_world(paths, model, data):
    generator = np.random.default_rng(3)
    room, angle = robot_poses(paths[0])
    robots = [(robot_state(model, room[i], angle[i]), alpha) for i, alpha in [(0, 1.0), (4, 0.42), (7, 0.28)]]
    points, colors = world_cloud(model, data, robots, generator)
    fig = plt.figure(figsize=(5.0 * CM, 4.2 * CM))
    ax = fig.add_axes((-0.06, -0.1, 1.12, 1.24), projection="3d")
    style_3d(ax, 34, -62, (SIZE[0], SIZE[1], 1.05))
    ax.scatter(*points.T, s=0.42, c=colors, linewidths=0, depthshade=False, rasterized=True)
    for index in range(1, len(paths)):
        path = to_room(paths[index])
        ax.plot(
            *path.T,
            np.full(HORIZON + 1, 0.01),
            color=mix(PINK, "black", 0.1),
            alpha=0.6,
            linewidth=0.55,
            solid_capstyle="round",
        )
    ax.plot(
        *room.T, np.full(HORIZON + 1, 0.012), color=mix(PINK, "black", 0.35), linewidth=1.25, solid_capstyle="round"
    )
    ax.scatter(
        *room[1:].T, np.full(HORIZON, 0.012), s=3.2, color=mix(PINK, "black", 0.35), linewidths=0, depthshade=False
    )
    ax.set_xlim(0, SIZE[0])
    ax.set_ylim(0, SIZE[1])
    ax.set_zlim(0, 1.05)
    fig.savefig(OUT / "world.pdf", dpi=600, transparent=True)
    plt.close(fig)


def robot_state(model, position, angle):
    qpos = model.key("home").qpos.copy()
    qpos[:2] = position
    qpos[3:7] = yaw_quat(angle)
    return qpos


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


def observations(paths, model, data):
    room, angle = robot_poses(paths[0])
    back = np.array([np.cos(angle[0]), np.sin(angle[0])])
    frames = {
        "obs_t2": (room[0] - 0.3 * back, angle[0] - 0.25),
        "obs_t1": (room[0] - 0.15 * back, angle[0] - 0.12),
        "obs_t": (room[0], angle[0]),
        "obs_goal": (room[-1], np.pi),
    }
    renderer = mujoco.Renderer(model, 192, 192)
    for name, (position, heading) in frames.items():
        data.qpos[:] = robot_state(model, position, heading)
        mujoco.mj_forward(model, data)
        renderer.update_scene(data, camera="head")
        plt.imsave(OUT / f"{name}.png", renderer.render())
    renderer.close()


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    paths = rollouts(torch.Generator().manual_seed(7))
    model, data = build_scene()
    figure_world(paths, model, data)
    figure_latent(paths)
    observations(paths, model, data)
