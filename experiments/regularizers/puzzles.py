"""The planning puzzles as tasks of the regularizer comparison: exact state graphs, data, probes and goals.

Every puzzle trains and plans on its hard map. A state is ``(x, y, has_key, checkpoints, box_x, box_y)`` plus a
heading for rendering; the graph holds every valid state and its four moves, so path lengths are exact numbers of
moves, through doors, box pushes, ice slides and checkpoint orders.
"""

import functools
from collections import deque

import torch

from torch_world.envs.puzzles import DIRECTIONS, PlanningPuzzle

UNREACHABLE = -1


class StateGraph:
    """All valid states of a puzzle, the state each move leads to, and the moves left to the goal."""

    def __init__(self, env):
        x0, y0, *_ = env.initial
        free = [(x, y) for y in range(env.height) for x in range(env.width) if (x, y) not in env.walls]
        keys = (0, 1) if env.key is not None else (0,)
        boxes = [xy for xy in free if xy != env.door] if env.task == "sokoban" else [(-1, -1)]
        self.states = [
            (x, y, key, progress, bx, by)
            for (x, y) in free
            for key in keys
            for progress in range(len(env.checkpoints) + 1)
            for bx, by in boxes
            if ((x, y) != env.door or key) and (x, y) != (bx, by)
        ]
        index = {s: i for i, s in enumerate(self.states)}
        self.next = torch.tensor(
            [[index[env.advance((*s, 0), d)[:6]] for d in DIRECTIONS] for s in self.states], dtype=torch.long
        )
        self.tensor = torch.tensor(self.states, dtype=torch.float32)
        goal = env.goal[:1].cpu()
        heading = torch.zeros(len(self.states), 1)
        self.solved = env.success(torch.cat([self.tensor, heading], 1), goal).cpu()
        self.to_goal = self._backward(self.solved)
        self.start = index[tuple(int(v) for v in env.initial[:6])]
        self.cell = (x0, y0)

    def _backward(self, sources):
        incoming = [[] for _ in self.states]
        for i, row in enumerate(self.next.tolist()):
            for j in set(row):
                incoming[j].append(i)
        dist = torch.full((len(self.states),), UNREACHABLE, dtype=torch.long)
        queue = deque(sources.nonzero().flatten().tolist())
        dist[list(queue)] = 0
        while queue:
            j = queue.popleft()
            for i in incoming[j]:
                if dist[i] == UNREACHABLE:
                    dist[i] = dist[j] + 1
                    queue.append(i)
        return dist

    def from_state(self, source):
        """Moves from state ``source`` to every state, ``UNREACHABLE`` where no sequence of moves gets there."""
        dist = torch.full((len(self.states),), UNREACHABLE, dtype=torch.long)
        dist[source], queue, table = 0, deque([source]), self.next.tolist()
        while queue:
            i = queue.popleft()
            for j in table[i]:
                if dist[j] == UNREACHABLE:
                    dist[j] = dist[i] + 1
                    queue.append(j)
        return dist

    @functools.cached_property
    def distances(self):
        """Moves between every pair of states ``(N, N)``, ``UNREACHABLE`` where none."""
        return torch.stack([self.from_state(i) for i in range(len(self.states))])

    def full(self, idx, heading):
        """Environment states ``(N, 7)`` for state indices ``idx`` and headings."""
        return torch.cat([self.tensor[idx], heading.float()[:, None]], 1)


class PuzzleTask:
    """One planning puzzle in one view, with the interface ``run.py`` uses for every task."""

    def __init__(self, puzzle, view, name):
        self.puzzle, self.view, self.name = puzzle, view, name
        self.steps = {"easy": 40, "hard": 240}
        self.graph = StateGraph(self.make(1, "cpu"))

    def make(self, n, device, view=None):
        return PlanningPuzzle(
            self.puzzle,
            difficulty="hard",
            view=view or self.view,
            batch_size=n,
            size=64,
            device=device,
            max_episode_steps=10_000,
        )

    def _random(self, n, generator):
        idx = torch.randint(len(self.graph.states), (n,), generator=generator)
        return idx, torch.randint(len(DIRECTIONS), (n,), generator=generator)

    def data(self, n, steps, generator, device, keep=0.8):
        """Sticky random walks from random valid states: ``pixels``, ``actions``, agent ``states`` and graph ``index``."""
        env = self.make(n, device)
        idx, heading = self._random(n, generator)
        action = torch.rand(n, 2, generator=generator) * 2 - 1
        frames, actions, positions, indices = [], [], [], []
        for t in range(steps):
            state = self.graph.full(idx, heading)
            frames.append(env.render(state.to(device)).cpu())
            positions.append(state[:, :2])
            indices.append(idx)
            fresh = torch.rand(n, 2, generator=generator) * 2 - 1
            action = torch.where(torch.rand(n, 1, generator=generator) < keep, action, fresh) if t else fresh
            if t == steps - 1:
                action = torch.zeros_like(action)
            actions.append(action)
            axis = action.abs().argmax(-1)
            sign = action.gather(1, axis[:, None]).squeeze(1) > 0
            direction = torch.where(axis == 0, torch.where(sign, 0, 2), torch.where(sign, 1, 3))
            moving = action.abs().amax(-1) >= 0.5
            moved = moving & (self.graph.next[idx, direction] != idx)
            idx = torch.where(moving, self.graph.next[idx, direction], idx)
            heading = torch.where(moved, direction, heading)
        return {
            "pixels": torch.stack(frames, 1),
            "actions": torch.stack(actions, 1),
            "states": torch.stack(positions, 1),
            "index": torch.stack(indices, 1),
        }

    def identity(self, data):
        """What locates each step of ``data`` for ``path``: its state index in the graph."""
        return data["index"]

    def targets(self, env, n, generator):
        """``n`` random states, as graph indices."""
        return torch.randint(len(self.graph.states), (n,), generator=generator)

    def states_of(self, idx):
        return self.graph.full(idx, torch.zeros(len(idx)))

    def path(self, env, a, b):
        """Moves from states ``a`` to states ``b`` (graph indices); negative where ``b`` cannot be reached."""
        return self.graph.distances[a, b].float()

    def goal_frames(self, env, states):
        """Every heading of each goal state ``(n, 7)``, rendered ``(n, 4, C, H, W)``: success ignores heading."""
        n = len(states)
        views = states.repeat_interleave(len(DIRECTIONS), 0).clone()
        views[:, 6] = torch.arange(len(DIRECTIONS), device=views.device).repeat(n).to(views)
        return env.render(views).unflatten(0, (n, len(DIRECTIONS)))

    def map_points(self, env):
        """The agent at every free cell, other parts of the state as at the start; color is moves from the start."""
        _, _, key, progress, bx, by = self.graph.states[self.graph.start]
        idx = [
            i for i, (x, y, k, p, sx, sy) in enumerate(self.graph.states) if (k, p, sx, sy) == (key, progress, bx, by)
        ]
        dist = self.graph.from_state(self.graph.start)[idx].float()
        keep = dist >= 0
        idx = torch.tensor(idx)[keep]
        heading = torch.tensor([env._facing(tuple(int(v) for v in self.graph.tensor[i, :2])) for i in idx])
        side = max(env.width, env.height)
        cells = self.graph.tensor[idx, :2]
        xy = (cells + 0.5 + torch.tensor([side - env.width, side - env.height]) / 2) / side
        return self.graph.full(idx, heading), xy, dist[keep]

    def goals(self, env, level, n, generator):
        """``n`` starts and goals: the puzzle's own start for hard, states 2 to 6 moves from the goal for easy."""
        goal = env.goal[:1].cpu().repeat(n, 1)
        if level == "hard":
            return torch.tensor(env.initial, dtype=torch.float).repeat(n, 1), goal
        near = ((self.graph.to_goal >= 2) & (self.graph.to_goal <= 6)).nonzero().flatten()
        idx = near[torch.randint(len(near), (n,), generator=generator)]
        return self.graph.full(idx, torch.randint(len(DIRECTIONS), (n,), generator=generator)), goal

    def background(self):
        env = self.make(1, "cpu", view="top")
        return env.render(torch.tensor(env.initial, dtype=torch.float)[None])[0]


PUZZLES = {
    "maze": "Maze",
    "key_door": "Key-door",
    "sokoban": "Sokoban",
    "ice": "Ice",
    "checkpoints": "Checkpoints",
}
VIEW_NAMES = {"top": "top", "first_person": "first-person"}


def puzzle_tasks():
    return {
        f"{puzzle}_{view}": PuzzleTask(puzzle, view, f"{name}, {VIEW_NAMES[view]}")
        for puzzle, name in PUZZLES.items()
        for view in VIEW_NAMES
    }
