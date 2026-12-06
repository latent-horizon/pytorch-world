"""Batched puzzle rendering in a light theme of the bone colormap; no image or plotting dependency.

The top view assembles cached sprites by index. The first-person view raycasts the
grid with a vectorized DDA, one ray per image column, and casts the floor per pixel.
"""

import math

import torch
from torch.nn import functional as F

BONE = {
    "ink": (0.086, 0.086, 0.119),
    "navy": (0.175, 0.175, 0.243),
    "slate": (0.261, 0.261, 0.363),
    "steel": (0.35, 0.361, 0.475),
    "pewter": (0.439, 0.484, 0.564),
    "stone": (0.525, 0.602, 0.65),
    "mist": (0.614, 0.725, 0.739),
    "frost": (0.727, 0.825, 0.825),
    "pale": (0.839, 0.897, 0.897),
    "paper": (0.92, 0.949, 0.949),
    "snow": (0.973, 0.983, 0.983),
    "white": (1.0, 1.0, 1.0),
}
FLOOR, WALL, GOAL, KEY, DOOR, CHECK_1, CHECK_2, CHECK_DONE_1, BOX, BOX_ON_GOAL = range(10)
CHECK_DONE_2 = 10
AGENT = 11
AGENT_ON_GOAL = 15
TILES = 19


def _color(name, device):
    return torch.tensor(BONE[name], device=device)


def _atlas(size, device, ice):
    # Supersampling is confined to the small shared atlas, never the state batch.
    n = size * 4
    axis = (torch.arange(n, device=device) + 0.5) / n * 2 - 1
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    tiles = torch.empty(TILES, n, n, 3, device=device)
    tiles[:] = _color("pale" if ice else "paper", device)
    if ice:
        sheen = ((x + y + 0.35).abs() < 0.05) | ((x + y - 0.55).abs() < 0.03)
        tiles[:, sheen] = _color("snow", device)

    def paint(ids, mask, name):
        for index in ids:  # a fixed number of shared sprites, independent of environment batch size
            tiles[index, mask] = _color(name, device)

    paint(range(TILES), (x.abs() > 0.95) | (y.abs() > 0.95), "frost" if ice else "pale")
    radius = (x.square() + y.square()).sqrt()
    tiles[WALL] = _color("pewter", device)
    goals = [GOAL, BOX_ON_GOAL, *range(AGENT_ON_GOAL, AGENT_ON_GOAL + 4)]
    paint(goals, radius < 0.9, "navy")
    paint(goals, radius < 0.72, "white")
    paint(goals, radius < 0.5, "navy")
    paint([GOAL], radius < 0.24, "white")
    key_ring = ((x + 0.28).square() + (y + 0.12).square()).sqrt()
    key = ((key_ring < 0.36) & (key_ring > 0.16)) | ((x > -0.03) & (x < 0.72) & ((y + 0.12).abs() < 0.10))
    key |= (x > 0.35) & (x < 0.67) & (y > -0.13) & (y < 0.26)
    paint([KEY], key, "navy")
    paint([DOOR], (x.abs() < 0.92) & (y.abs() < 0.92), "steel")
    paint([DOOR], ((x.abs() < 0.92) & ((y * 4).frac().abs() < 0.12)), "slate")
    paint([DOOR], (radius < 0.22) | ((x.abs() < 0.09) & (y > 0) & (y < 0.42)), "ink")
    for index, number, done in [
        (CHECK_1, 1, False),
        (CHECK_2, 2, False),
        (CHECK_DONE_1, 1, True),
        (CHECK_DONE_2, 2, True),
    ]:
        paint([index], radius < 0.78, "frost" if done else "slate")
        paint([index], (radius < 0.78) & (radius > 0.66), "mist" if done else "navy")
        digit = (x.abs() < 0.09) & (y.abs() < 0.42)
        if number == 2:
            digit = ((y.abs() < 0.09) | ((y.abs() - 0.38).abs() < 0.09)) & (x.abs() < 0.33)
            digit |= ((x - 0.25).abs() < 0.09) & (y > -0.38) & (y < 0)
            digit |= ((x + 0.25).abs() < 0.09) & (y > 0) & (y < 0.38)
        paint([index], digit, "mist" if done else "white")
    box = (x.abs() < 0.72) & (y.abs() < 0.72)
    paint([BOX, BOX_ON_GOAL], box, "navy")
    paint([BOX, BOX_ON_GOAL], (x.abs() < 0.58) & (y.abs() < 0.58), "steel")
    paint([BOX, BOX_ON_GOAL], box & (((x - y).abs() < 0.08) | ((x + y).abs() < 0.08)), "navy")
    for base in (AGENT, AGENT_ON_GOAL):
        for heading in range(4):
            angle = heading * math.pi / 2
            u = x * math.cos(angle) + y * math.sin(angle)
            v = -x * math.sin(angle) + y * math.cos(angle)
            body = radius < 0.62
            paint([base + heading], radius < 0.7, "white")
            paint([base + heading], body, "ink")
            paint([base + heading], body & (u > 0.05) & (v.abs() < 0.62 - u * 0.75), "stone")
            paint([base + heading], ((u - 0.34).square() + v.square()) < 0.012, "white")
    return F.avg_pool2d(tiles.permute(0, 3, 1, 2), 4).permute(0, 2, 3, 1)


def _shadow(env, tile):
    """Static drop shadow cast down and right by the walls, as a multiplicative image."""
    mask = env._wall_mask.float().repeat_interleave(tile, 0).repeat_interleave(tile, 1)
    offset = max(1, tile // 4)
    shifted = F.pad(mask, (offset, 0, offset, 0))[: mask.shape[0], : mask.shape[1]]
    return 1 - 0.18 * shifted * (1 - mask)


def _layout(env, state):
    """Per-lane cell ids: walls, goal, and the dynamic key, door, checkpoints and box."""
    ids = env._wall_mask.long().expand(len(state), -1, -1).clone()
    batch = torch.arange(len(state), device=env.device)
    ids[:, env.target[1], env.target[0]] = GOAL
    if env.key is not None:
        locked = batch[state[:, 2] == 0]
        ids[locked, env.key[1], env.key[0]] = KEY
        ids[locked, env.door[1], env.door[0]] = DOOR
    for j, (x, y) in enumerate(env.checkpoints):
        ids[:, y, x] = torch.where(state[:, 3] <= j, CHECK_1 + j, CHECK_DONE_1 if j == 0 else CHECK_DONE_2)
    if env.task == "sokoban":
        xy = state[:, 4:6].long()
        on_goal = (xy == torch.tensor(env.target, device=env.device)).all(-1)
        ids[batch, xy[:, 1], xy[:, 0]] = BOX + on_goal.long() * (BOX_ON_GOAL - BOX)
    return ids


def render_puzzle(env, state, size):
    """Top view: cached sprites by index, square cells, wall shadows and a heading-aware agent."""
    side = max(env.width, env.height)
    tile = max(2, math.ceil(size / side))
    if tile not in env._sprite_cache:
        env._sprite_cache[tile] = (_atlas(tile, env.device, env.task == "ice"), _shadow(env, tile))
    atlas, shadow = env._sprite_cache[tile]
    ids = _layout(env, state)
    batch = torch.arange(len(state), device=env.device)
    xy = state[:, :2].long()
    on_goal = ids[batch, xy[:, 1], xy[:, 0]] == GOAL
    ids[batch, xy[:, 1], xy[:, 0]] = torch.where(on_goal, AGENT_ON_GOAL, AGENT) + state[:, 6].long()
    pixels = atlas[ids].permute(0, 5, 1, 3, 2, 4).reshape(len(state), 3, env.height * tile, env.width * tile)
    walls = (ids == WALL).repeat_interleave(tile, 1).repeat_interleave(tile, 2)
    pixels = pixels * torch.where(walls, 1.0, shadow)[:, None]
    dx, dy = (side - env.width) * tile, (side - env.height) * tile
    background = _color("paper", env.device)
    pixels = F.pad(pixels, (dx // 2, dx - dx // 2, dy // 2, dy - dy // 2), value=-1)
    pixels = torch.where(pixels < 0, background[:, None, None], pixels)
    return F.interpolate(pixels, (size, size), mode="bilinear", align_corners=False, antialias=True)


def _surface_colors(device):
    """Wall colors by cell id, indexed as (id, lit_face)."""
    colors = torch.zeros(TILES, 2, 3, device=device)
    for index, (dark, lit) in {
        WALL: ("stone", "mist"),
        DOOR: ("slate", "steel"),
        BOX: ("navy", "slate"),
        BOX_ON_GOAL: ("slate", "steel"),
    }.items():
        colors[index, 0], colors[index, 1] = _color(dark, device), _color(lit, device)
    return colors


def _floor_colors(device, ice):
    """Checker colors of plain floor, and marker colors by cell id (zero where a cell has none)."""
    checker = torch.stack([_color(name, device) for name in (("pale", "frost") if ice else ("snow", "pale"))])
    markers = torch.zeros(TILES, 3, device=device)
    for index, name in {
        GOAL: "ink",
        KEY: "navy",
        CHECK_1: "slate",
        CHECK_2: "slate",
        CHECK_DONE_1: "frost",
        CHECK_DONE_2: "frost",
    }.items():
        markers[index] = _color(name, device)
    return checker, markers


def render_first_person(env, state, size, fov=1.3, fog=0.06, setback=0.4):
    """First-person view: raycast walls, door and box; cast the floor with goal, key and checkpoint tiles.

    The camera stands ``setback`` cells behind the agent's cell centre, at half wall height, and
    looks along its heading with a field of view of ``fov`` radians and square pixels. Images are rendered at twice ``size`` and
    averaged, so edges stay smooth at observation resolution.
    """
    device, lanes, n = env.device, len(state), size * 2
    ids = _layout(env, state)
    solid = (ids == WALL) | (ids == DOOR) | (ids == BOX) | (ids == BOX_ON_GOAL)
    heading = state[:, 6].long()
    angle = heading.float() * (math.pi / 2)
    direction = torch.stack((angle.cos(), angle.sin()), -1).round()
    plane = torch.stack((-direction[:, 1], direction[:, 0]), -1) * math.tan(fov / 2)
    origin = state[:, :2] + 0.5 - direction * setback
    focal = 0.5 / math.tan(fov / 2)
    column = (torch.arange(n, device=device) + 0.5) / n * 2 - 1
    rays = direction[:, None] + plane[:, None] * column[None, :, None]
    cell = origin.floor().long()[:, None].expand(-1, n, -1).clone()
    delta = (1 / rays.abs().clamp_min(1e-9)).clamp_max(1e9)
    step = torch.where(rays < 0, -1, 1)
    side_dist = torch.where(rays < 0, origin[:, None] - cell, cell + 1 - origin[:, None]) * delta
    hit = torch.zeros(lanes, n, dtype=torch.bool, device=device)
    face = torch.zeros(lanes, n, dtype=torch.long, device=device)
    batch = torch.arange(lanes, device=device)[:, None].expand(-1, n)
    for _ in range(env.width + env.height):
        axis = (side_dist[..., 1] < side_dist[..., 0]).long()
        advance = ~hit
        cell = cell + F.one_hot(axis, 2) * step * advance[..., None]
        side_dist = side_dist + F.one_hot(axis, 2) * delta * advance[..., None]
        face = torch.where(advance, axis, face)
        x, y = cell[..., 0].clamp(0, env.width - 1), cell[..., 1].clamp(0, env.height - 1)
        hit = hit | solid[batch, y, x]
        if hit.all():
            break
    distance = (side_dist.gather(-1, face[..., None]) - delta.gather(-1, face[..., None]))[..., 0].clamp_min(1e-3)
    struck = ids[batch, cell[..., 1].clamp(0, env.height - 1), cell[..., 0].clamp(0, env.width - 1)]
    along = (
        origin[:, None].flip(-1).expand(-1, n, -1).gather(-1, face[..., None])[..., 0]
        + distance * rays.flip(-1).gather(-1, face[..., None])[..., 0]
    )
    along = along.frac()

    rows = (torch.arange(n, device=device) + 0.5) / n * 2 - 1
    half = (focal / distance)[:, None, :]
    wall = rows[None, :, None].abs() < half
    height = (rows[None, :, None] / half).clamp(-1, 1)
    surface = _surface_colors(device)[struck, (face == 0).long()]
    seam = (along[:, None, :] < 0.04) | (along[:, None, :] > 0.96) | (height.abs() > 0.94)
    is_box = ((struck == BOX) | (struck == BOX_ON_GOAL))[:, None, :]
    brace = is_box & (
        ((along[:, None, :] - (height + 1) / 2).abs() < 0.05)
        | ((along[:, None, :] + (height + 1) / 2 - 1).abs() < 0.05)
    )
    bands = (struck == DOOR)[:, None, :] & ((height * 4).frac().abs() < 0.1)
    wall_color = surface[:, None].expand(-1, n, -1, -1) * torch.where(seam | brace | bands, 0.8, 1.0)[..., None]
    wall_color = _fogged(wall_color, distance[:, None, :, None].expand(-1, n, -1, -1), fog, device)

    below = rows > 0
    row_distance = (focal / rows.clamp_min(1e-6))[None, :, None, None]
    world = origin[:, None, None] + rays[:, None] * row_distance
    floor_cell = world.floor().long()
    fx, fy = floor_cell[..., 0].clamp(0, env.width - 1), floor_cell[..., 1].clamp(0, env.height - 1)
    floor_id = ids[batch[:, None, :].expand(-1, n, -1), fy, fx]
    checker = ((floor_cell[..., 0] + floor_cell[..., 1]) % 2).abs()
    local = world.frac() * 2 - 1
    marker = local.square().sum(-1).sqrt() < 0.72
    checker_colors, marker_colors = _floor_colors(device, env.task == "ice")
    marked = marker & (marker_colors[floor_id].sum(-1) > 0)
    tile_color = torch.where(marked[..., None], marker_colors[floor_id], checker_colors[checker])
    edge = (local.abs() > 0.94).any(-1)
    tile_color = tile_color * torch.where(edge, 0.94, 1.0)[..., None]
    floor_color = _fogged(tile_color, row_distance.expand(lanes, n, n, 1), fog, device)

    sky = torch.lerp(_color("white", device), _color("pale", device), (1 + rows).clamp(0, 1)[:, None] ** 2)
    image = torch.where(below[None, :, None, None], floor_color, sky[None, :, None, :].expand(lanes, -1, n, -1))
    image = torch.where(wall[..., None], wall_color, image)
    image = image.permute(0, 3, 1, 2)
    return F.avg_pool2d(image, 2).clamp(0, 1)


def _fogged(color, distance, fog, device):
    return torch.lerp(_color("snow", device), color, torch.exp(-fog * distance))
