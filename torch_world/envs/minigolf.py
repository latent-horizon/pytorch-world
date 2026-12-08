"""Mini-golf: one action is one shot, the ball rolls with friction, bounces off rails and posts, and drops in the cup."""

import heapq
import math

import torch
import torch.nn.functional as F

from torch_world.envs.benchmark import BenchmarkEnv, Transition

HOLES = {
    "valley": (
        "############",
        "#vvvvvvvvvv#",
        "#vvvvvvvvvv#",
        "#.T......H.#",
        "#^^^^^^^^^^#",
        "#^^^^^^^^^^#",
        "############",
    ),
    "straight": (
        "############",
        "#..........#",
        "#.T......H.#",
        "#..........#",
        "############",
    ),
    "uphill": (
        "############",
        "#..........#",
        "#.T.<<<<<H.#",
        "#..........#",
        "############",
    ),
    "water": (
        "############",
        "#..........#",
        "#...WWWW...#",
        "#.T.WWWW.H.#",
        "#...WWWW...#",
        "#...WWWW...#",
        "############",
    ),
    "posts": (
        "############",
        "#..........#",
        "#....O.....#",
        "#.T.....O.H#",
        "#....O.....#",
        "#..........#",
        "############",
    ),
    "island": (
        "############",
        "#..........#",
        "#.WWWWWWWW.#",
        "#.W......W.#",
        "#.W..H...W.#",
        "#.WWWW.WWW.#",
        "#..........#",
        "#....T.....#",
        "############",
    ),
    "pinball": (
        "############",
        "#...O...O..#",
        "#.T....O..H#",
        "#...O..O...#",
        "#.O...O..O.#",
        "#....O...O.#",
        "############",
    ),
    "dogleg": (
        "##########",
        "#........#",
        "#........#",
        "#..#####.#",
        "#..#   #.#",
        "#..#   #.#",
        "#T.#   #H#",
        "#..#   #.#",
        "####   ###",
    ),
    "sand": (
        "############",
        "#......SSS.#",
        "#......SS..#",
        "#.T....S.H.#",
        "#......SS..#",
        "#......SSS.#",
        "############",
    ),
    "maze": (
        "############",
        "#T...#.....#",
        "#....#.....#",
        "#..###..#..#",
        "#.......#..#",
        "#####...#..#",
        "#.......####",
        "#.........H#",
        "############",
    ),
    "zigzag": (
        "############",
        "#T.........#",
        "#..........#",
        "#######....#",
        "#..........#",
        "#..........#",
        "#....#######",
        "#.........H#",
        "############",
    ),
    "spiral": (
        "############",
        "#T.........#",
        "#..........#",
        "#.######...#",
        "#.#....#...#",
        "#.#.H..#...#",
        "#.#..###...#",
        "#.#........#",
        "#.##########",
        "#..........#",
        "############",
    ),
    "bunkers": (
        "############",
        "#SSSSSSSSSS#",
        "#SS...SS..S#",
        "#.T.S...SHS#",
        "#SS...SS..S#",
        "#SSSSSSSSSS#",
        "############",
    ),
}
"""The built-in holes as ASCII maps, easiest first: ``#`` rail, ``.`` fairway, ``T`` tee, ``H`` hole, ``S`` sand,
``W`` water, ``O`` round post and ``^ v < >`` a slope falling that way."""

DIFFICULTY = {
    "valley": "easy",
    "straight": "easy",
    "uphill": "easy",
    "water": "easy",
    "posts": "medium",
    "island": "medium",
    "pinball": "medium",
    "dogleg": "medium",
    "sand": "hard",
    "maze": "hard",
    "zigzag": "hard",
    "spiral": "hard",
    "bunkers": "hard",
}
"""Each hole's tier, ``easy``, ``medium`` or ``hard``, from how often random shots hole out."""

SYMBOLS = "#.THSWO^v<> "
SLOPES = {"^": (0.0, -1.0), "v": (0.0, 1.0), "<": (-1.0, 0.0), ">": (1.0, 0.0)}
PALETTE = {
    "rail": (0.541, 0.353, 0.204),
    "rail_edge": (0.431, 0.278, 0.157),
    "felt": (0.247, 0.604, 0.310),
    "stripe": (0.282, 0.659, 0.345),
    "slope": (0.373, 0.722, 0.424),
    "chevron": (0.62, 0.84, 0.65),
    "sand": (0.910, 0.812, 0.541),
    "water": (0.247, 0.498, 0.816),
    "ripple": (0.42, 0.63, 0.88),
    "post": (0.753, 0.224, 0.169),
    "post_top": (0.878, 0.353, 0.290),
    "cup": (0.078, 0.149, 0.102),
    "tee": (0.184, 0.478, 0.239),
    "pole": (1.0, 1.0, 1.0),
    "flag": (0.906, 0.298, 0.235),
    "ball": (1.0, 1.0, 1.0),
}


class MiniGolf(BenchmarkEnv):
    """Top-down mini-golf on a grid course, batched in PyTorch.

    An action ``(dx, dy)`` in ``[-1, 1]²`` is one shot: its direction and, by its length, its power (a length below
    ``0.1`` waits). The ball then rolls with constant rolling friction (more in sand), is pulled downhill on slopes,
    bounces off rails and round posts with restitution ``0.8``, and drops in the cup if it crosses it slower than the
    capture speed; faster balls lip out. A ball that stops in water goes back to where the shot was played. Each step
    simulates the whole shot, so the observation is the ball at rest and a hole takes one to a few steps.

    State is ``(x, y, holed)`` in cell units (``x`` right, ``y`` down the map). ``distance`` is the length of the
    shortest path to the cup around rails and water, so planners and metrics see the course, not the straight
    line. ``hole`` picks a built-in course from ``HOLES``; ``course`` takes an ASCII map to define a new one.
    """

    action_dim, state_dim = 2, 3
    friction, sand_friction, slope_pull = 0.004, 0.03, 0.006
    max_speed, capture_speed, cup_radius, post_radius, restitution = 0.42, 0.16, 0.32, 0.42, 0.8
    substeps = 400

    def __init__(
        self,
        hole="straight",
        *,
        course=None,
        batch_size=1,
        size=None,
        device=None,
        max_episode_steps=6,
        quality="high",
        render_size=None,
    ):
        super().__init__(batch_size, size, device, max_episode_steps, quality=quality, render_size=render_size)
        if course is None and hole not in HOLES:
            raise ValueError(f"Unknown hole {hole!r}; choose from {tuple(HOLES)}")
        self.hole = hole
        self.course = tuple(course or HOLES[hole])
        if len(self.course) < 3 or len(set(map(len, self.course))) != 1:
            raise ValueError("course must be a rectangular map with at least three rows")
        if any(c not in SYMBOLS for line in self.course for c in line):
            raise ValueError(f"course symbols must be among {SYMBOLS!r}")
        cells = {
            c: [(x, y) for y, line in enumerate(self.course) for x, ch in enumerate(line) if ch == c] for c in SYMBOLS
        }
        if len(cells["T"]) != 1 or len(cells["H"]) != 1:
            raise ValueError("course must contain exactly one tee 'T' and one hole 'H'")
        self.height, self.width = len(self.course), len(self.course[0])
        border = [self.course[0], self.course[-1], *(line[0] + line[-1] for line in self.course)]
        if any(c not in "# " for line in border for c in line):
            raise ValueError("course must be closed by rails '#'")
        grid = torch.tensor([[SYMBOLS.index(c) for c in line] for line in self.course], device=self.device)
        self._grid = grid
        self._solid = (grid == SYMBOLS.index("#")) | (grid == SYMBOLS.index(" "))
        self._sand = grid == SYMBOLS.index("S")
        self._water = grid == SYMBOLS.index("W")
        self._pull = torch.zeros(self.height, self.width, 2, device=self.device)
        for symbol, direction in SLOPES.items():
            self._pull[grid == SYMBOLS.index(symbol)] = torch.tensor(direction, device=self.device)
        self.posts = torch.tensor(cells["O"], dtype=torch.float32, device=self.device).reshape(-1, 2) + 0.5
        self.tee = torch.tensor(cells["T"][0], dtype=torch.float32, device=self.device) + 0.5
        self.cup = torch.tensor(cells["H"][0], dtype=torch.float32, device=self.device) + 0.5
        self._field = self._distance_field(cells)
        self._background = {}
        self.initial = (*self.tee.tolist(), 0.0)
        self.state = torch.tensor(self.initial, device=self.device).repeat(batch_size, 1)
        self.goal = torch.tensor((*self.cup.tolist(), 1.0), device=self.device).repeat(batch_size, 1)

    def _distance_field(self, cells):
        """Shortest path in cells from every cell centre to the cup, around rails and water (8-connected)."""
        blocked = self._solid | self._water
        dist = torch.full((self.height, self.width), math.inf)
        hx, hy = cells["H"][0]
        dist[hy, hx], heap = 0.0, [(0.0, hx, hy)]
        steps = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy]
        free = (~blocked).cpu()
        while heap:
            d, x, y = heapq.heappop(heap)
            if d > dist[y, x]:
                continue
            for dx, dy in steps:
                nx, ny = x + dx, y + dy
                if not (0 <= nx < self.width and 0 <= ny < self.height and free[ny, nx]):
                    continue
                if dx and dy and not (free[y, nx] and free[ny, x]):
                    continue
                nd = d + math.hypot(dx, dy)
                if nd < dist[ny, nx]:
                    dist[ny, nx] = nd
                    heapq.heappush(heap, (nd, nx, ny))
        return dist.to(self.device)

    def _cell(self, xy):
        x = xy[..., 0].floor().long().clamp(0, self.width - 1)
        y = xy[..., 1].floor().long().clamp(0, self.height - 1)
        return x, y

    def _blocked(self, xy):
        x, y = self._cell(xy)
        return self._solid[y, x]

    def reset(self, state=None, generator=None, *, seed=None):
        if seed is not None and generator is not None:
            raise ValueError("Pass seed or generator, not both")
        self._reset_episode()
        state = torch.tensor(self.initial, device=self.device).repeat(self.batch_size, 1) if state is None else state
        state = torch.as_tensor(state, dtype=torch.float32, device=self.device)
        if state.shape != (self.batch_size, self.state_dim) or not torch.isfinite(state).all():
            raise ValueError(f"Expected finite states of shape {(self.batch_size, self.state_dim)}")
        x, y = self._cell(state[:, :2])
        inside = (state[:, 0] > 0) & (state[:, 0] < self.width) & (state[:, 1] > 0) & (state[:, 1] < self.height)
        if not (inside & ~self._solid[y, x] & ~self._water[y, x]).all():
            raise ValueError("The ball must start on the course, not in a rail or in water")
        self.state = state.clone()
        return self.render()

    def simulate(self, state, action, path=False):
        """The state ``(N, 3)`` after playing shots ``action`` ``(N, 2)`` from ``state``, without changing the env.

        With ``path=True`` it also returns the ball's positions ``(S, N, 2)`` at every substep of the roll.
        """
        state = torch.as_tensor(state, dtype=torch.float32, device=self.device).clone()
        action = torch.as_tensor(action, dtype=torch.float32, device=self.device).clamp(-1, 1)
        power = action.norm(dim=-1).clamp(max=1)
        rolling = (power >= 0.1) & (state[:, 2] < 0.5)
        velocity = action / action.norm(dim=-1, keepdim=True).clamp_min(1e-9) * (power * self.max_speed)[:, None]
        velocity = torch.where(rolling[:, None], velocity, 0.0)
        origin, xy = state[:, :2].clone(), state[:, :2].clone()
        holed = state[:, 2] > 0.5
        positions = [xy]
        for _ in range(self.substeps):
            if not rolling.any():
                break
            x, y = self._cell(xy)
            velocity = velocity + self._pull[y, x] * self.slope_pull * rolling[:, None]
            speed = velocity.norm(dim=-1)
            drag = torch.where(self._sand[y, x], self.sand_friction, self.friction)
            velocity = velocity * ((speed - drag).clamp_min(0) / speed.clamp_min(1e-9))[:, None]
            step = torch.where(rolling[:, None], velocity, 0.0)
            hit_x = self._blocked(torch.stack([xy[:, 0] + step[:, 0], xy[:, 1]], -1))
            hit_y = self._blocked(torch.stack([xy[:, 0], xy[:, 1] + step[:, 1]], -1))
            corner = ~hit_x & ~hit_y & self._blocked(xy + step)
            flip = torch.stack([hit_x | corner, hit_y | corner], -1)
            velocity = torch.where(flip, -velocity * self.restitution, velocity)
            step = torch.where(flip, 0.0, step)
            xy = xy + step
            if len(self.posts):
                offset = xy[:, None] - self.posts[None]
                gap = offset.norm(dim=-1)
                inside, nearest = (gap - self.post_radius).min(-1)
                bounce = (inside < 0) & rolling
                normal = offset[torch.arange(len(xy)), nearest] / gap.gather(1, nearest[:, None]).clamp_min(1e-9)
                along = (velocity * normal).sum(-1, keepdim=True)
                reflected = (velocity - 2 * along * normal) * self.restitution
                velocity = torch.where(bounce[:, None] & (along < 0), reflected, velocity)
                pushed = self.posts[nearest] + normal * self.post_radius
                xy = torch.where(bounce[:, None], pushed, xy)
            speed = velocity.norm(dim=-1)
            drop = rolling & ((xy - self.cup).norm(dim=-1) < self.cup_radius) & (speed < self.capture_speed)
            holed = holed | drop
            xy = torch.where(drop[:, None], self.cup.expand_as(xy), xy)
            x, y = self._cell(xy)
            flat = self._pull[y, x].abs().sum(-1) == 0
            stopped = rolling & (((speed <= 1e-6) & flat) | drop)
            splash = stopped & self._water[y, x] & ~drop
            xy = torch.where(splash[:, None], origin, xy)
            rolling = rolling & ~stopped
            velocity = torch.where(rolling[:, None], velocity, 0.0)
            positions.append(xy)
        x, y = self._cell(xy)
        wet = self._water[y, x] & ~holed
        xy = torch.where(wet[:, None], origin, xy)
        end = torch.cat([xy, holed.float()[:, None]], -1)
        return (end, torch.stack(positions)) if path else end

    def step(self, action):
        action = self._action(action)
        active = ~self.transition.done
        moved = self.simulate(self.state, action)
        self.state = torch.where(active[:, None], moved, self.state)
        self.elapsed += active
        success = self.success(self.state, self.goal)
        terminated = self.transition.terminated | (success & active)
        truncated = self.transition.truncated | ((self.elapsed >= self.max_episode_steps) & ~terminated)
        self.transition = Transition(torch.where(active, success.float() - 0.1, 0), terminated, truncated, success)
        return self.render()

    def position(self, states):
        return states[..., :2]

    object_position = position

    def distance(self, states, goal=None):
        """Path length in cells from the ball to the cup through the course; zero once holed."""
        x, y = self._cell(states[..., :2])
        cell = self._field[y, x]
        centre = torch.stack([x, y], -1).float() + 0.5
        d = cell + (states[..., :2] - centre).norm(dim=-1)
        return torch.where(states[..., 2] > 0.5, 0.0, d)

    def success(self, states, goal=None):
        return states[..., 2] > 0.5

    def tasks(self, generator=None):
        return self.state.clone(), self.goal.clone()

    def reference_policy(self):
        return ShotSearch(self)

    def _course_image(self, size):
        """The course without the ball, ``(3, size, size)``, drawn at 4x and averaged."""
        if size in self._background:
            return self._background[size]
        side = max(self.width, self.height)
        n = size * 4
        u = (torch.arange(n, device=self.device) + 0.5) / n * side
        px = u[None, :].expand(n, n) - (side - self.width) / 2
        py = u[:, None].expand(n, n) - (side - self.height) / 2
        xy = torch.stack([px, py], -1)
        x, y = self._cell(xy)
        outside = (px < 0) | (px >= self.width) | (py < 0) | (py >= self.height)
        kind = torch.where(outside, SYMBOLS.index("#"), self._grid[y, x])
        c = {name: torch.tensor(value, device=self.device) for name, value in PALETTE.items()}
        fx, fy = px - px.floor(), py - py.floor()
        image = torch.where((y % 2 == 0)[..., None], c["felt"], c["stripe"]).expand(n, n, 3).clone()
        slope = self._pull[y, x]
        on_slope = (slope.abs().sum(-1) > 0) & ~outside
        image[on_slope] = c["slope"]
        along = (fx - 0.5) * slope[..., 0] + (fy - 0.5) * slope[..., 1]
        across = ((fx - 0.5) * slope[..., 1] - (fy - 0.5) * slope[..., 0]).abs()
        chevron = on_slope & ((along + across - 0.05).abs() < 0.07) & (across < 0.3)
        image[chevron] = c["chevron"]
        image[(kind == SYMBOLS.index("S")) & ~outside] = c["sand"]
        water = (kind == SYMBOLS.index("W")) & ~outside
        image[water] = c["water"]
        image[water & ((fy * 3 + 0.4 * torch.sin(fx * 6.28)).frac() < 0.12)] = c["ripple"]
        rail = (kind == SYMBOLS.index("#")) | (kind == SYMBOLS.index(" ")) | outside
        image[rail] = c["rail"]
        image[rail & ((fy < 0.08) | (fx < 0.08))] = c["rail_edge"]
        tee = (xy - self.tee).norm(dim=-1)
        image[(tee < 0.42) & (tee > 0.3)] = c["tee"]
        for post in self.posts:
            r = (xy - post).norm(dim=-1)
            image[r < self.post_radius] = c["post"]
            image[r < self.post_radius * 0.55] = c["post_top"]
        r = (xy - self.cup).norm(dim=-1)
        image[r < self.cup_radius] = c["cup"]
        pole = ((px - self.cup[0]).abs() < 0.05) & (py < self.cup[1]) & (py > self.cup[1] - 1.1)
        image[pole] = c["pole"]
        flag_y = py - (self.cup[1] - 1.1)
        flag = (
            (px > self.cup[0])
            & (flag_y > 0)
            & (flag_y < 0.45)
            & (px - self.cup[0] < 0.7 * (1 - (flag_y - 0.225).abs() / 0.225))
        )
        image[flag] = c["flag"]
        image = F.avg_pool2d(image.permute(2, 0, 1)[None], 4)[0]
        self._background[size] = image
        return image

    def _render_at(self, state, size):
        state = self.state if state is None else torch.as_tensor(state, dtype=torch.float32, device=self.device)
        image = self._course_image(size).expand(len(state), -1, -1, -1)
        side = max(self.width, self.height)
        offset = torch.tensor([(side - self.width) / 2, (side - self.height) / 2], device=self.device)
        centre = (state[:, :2] + offset) / side * size
        holed = state[:, 2] > 0.5
        radius = torch.where(holed, 0.17, 0.27) * size / side
        radius = torch.maximum(radius, torch.full_like(radius, 0.9))
        u = torch.arange(size, device=self.device) + 0.5
        d = (
            (u[None, None, :] - centre[:, 0, None, None]) ** 2 + (u[None, :, None] - centre[:, 1, None, None]) ** 2
        ).sqrt()
        cover = (radius[:, None, None] + 0.5 - d).clamp(0, 1)[:, None]
        ball = torch.tensor(PALETTE["ball"], device=self.device)[None, :, None, None]
        return image * (1 - cover) + ball * cover

    def render(self, state=None):
        return self._render_at(state, self.size)

    def render_frame(self, state=None):
        return self._render_at(state, self.render_size)

    def render_goal_frame(self):
        return self.render_frame(self.goal)


class ShotSearch:
    """Reference player: tries a fan of shots in the simulator and plays the one that ends nearest the cup.

    ``angles`` directions times ``powers`` strengths are simulated from each lane's ball; a holed shot wins, then the
    shortest remaining path. It looks one shot ahead, so it plays the course a shot at a time like a careful beginner.
    """

    def __init__(self, env, angles=96, powers=16):
        self.env, self.max_steps = env, env.max_episode_steps
        theta = torch.arange(angles, device=env.device) * (2 * math.pi / angles)
        power = torch.linspace(0.12, 1.0, powers, device=env.device)
        direction = torch.stack([theta.cos(), theta.sin()], -1)
        self.shots = (direction[:, None] * power[None, :, None]).reshape(-1, 2)

    def __call__(self, observation=None):
        env, shots = self.env, self.shots
        n, k = env.batch_size, len(shots)
        start = env.state.repeat_interleave(k, 0)
        end = env.simulate(start, shots.repeat(n, 1)).view(n, k, -1)
        score = env.distance(end) - 1000 * env.success(end).float() + 0.01 * shots.norm(dim=-1)
        return shots[score.argmin(-1)]
