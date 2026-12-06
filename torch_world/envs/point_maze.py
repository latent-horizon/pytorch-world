from collections import deque

import torch
from torch import Tensor

from torch_world.envs.point_mass import PointMass
from torch_world.envs.sdf import box, grid, paint, union

LAYOUTS = {
    "umaze": ("#####", "#OOO#", "###O#", "#OOO#", "#####"),
    "medium": (
        "########",
        "#OO##OO#",
        "#OO#OOO#",
        "##OOO###",
        "#OO#OOO#",
        "#O#OO#O#",
        "#OOO#OO#",
        "########",
    ),
}


class PointMaze(PointMass):
    """D4RL's PointMaze seen from above: a point mass in a grid maze of square cells, rendered as an image.

    ``layout`` is ``"umaze"`` (5 x 5), ``"medium"`` (8 x 8) or a square grid of rows of ``"#"`` (wall) and ``"O"``
    (free); row 0 is the top of the image. The maze fills the unit square, one cell ``1 / max(rows, cols)`` wide. Actions are velocities
    in ``[-1, 1]^2`` scaled by ``max_step`` (half a cell by default); a move is integrated in ``substeps`` and a substep
    that would bring the point within ``margin`` of a wall is undone. Success is coming within ``radius`` (half a cell)
    of the goal.

    Distances through the maze count cells: ``cells(a, b)`` is the length of the shortest path between the cells of
    ``a`` and ``b`` moving between side-adjacent free cells, and ``tasks`` draws start and goal states whose cell
    distance lies in a range, so short (easy) and long (hard) tasks can be scored apart. ``collect`` keeps each action
    with probability 0.8, so that episodes wander along the corridors.

    Fu et al., "D4RL: Datasets for Deep Data-Driven Reinforcement Learning", 2020.
    Paper: https://arxiv.org/abs/2004.07219
    """

    env_id = "PointMaze-v0"

    def __init__(
        self,
        layout: str | tuple[str, ...] = "umaze",
        batch_size: int = 1,
        size: int = 64,
        max_step: float | None = None,
        sigma: float | None = None,
        substeps: int = 4,
        device=None,
    ):
        rows = LAYOUTS[layout] if isinstance(layout, str) else tuple(layout)
        if len({len(row) for row in rows}) != 1:
            raise ValueError("every row of the layout needs the same length")
        if len(rows) != len(rows[0]):
            raise ValueError(f"the layout must be square, not {len(rows)} x {len(rows[0])}; pad it with walls")
        self.layout = rows
        self.cell = 1 / max(len(rows), len(rows[0]))
        self.walls = torch.tensor([[c == "#" for c in row] for row in rows])
        max_step = 0.5 * self.cell if max_step is None else max_step
        sigma = 0.25 * self.cell if sigma is None else sigma
        super().__init__(batch_size, size, max_step, sigma, device=device)
        self.substeps, self.margin, self.radius = substeps, sigma / 2, 0.5 * self.cell
        self.free_cells = (~self.walls).nonzero()
        self.distances = self._cell_distances()
        self._wall_sdf = None

    def _cell_distances(self) -> Tensor:
        index = {tuple(rc): i for i, rc in enumerate(self.free_cells.tolist())}
        out = torch.full((len(index), len(index)), -1, dtype=torch.long)
        for (r, c), source in index.items():
            out[source, source] = 0
            queue = deque([(r, c)])
            while queue:
                r0, c0 = queue.popleft()
                for r1, c1 in ((r0 + 1, c0), (r0 - 1, c0), (r0, c0 + 1), (r0, c0 - 1)):
                    target = index.get((r1, c1))
                    if target is not None and out[source, target] < 0:
                        out[source, target] = out[source, index[(r0, c0)]] + 1
                        queue.append((r1, c1))
        return out

    def cell_of(self, state: Tensor) -> Tensor:
        """``(row, col)`` indices ``(..., 2)`` of the cells holding positions ``(..., 2)``."""
        R, C = self.walls.shape
        col = (state[..., 0] / self.cell).floor().long().clamp(0, C - 1)
        row = (state[..., 1] / self.cell).floor().long().clamp(0, R - 1)
        return torch.stack([row, col], -1)

    def blocked(self, state: Tensor) -> Tensor:
        """Whether positions ``(..., 2)`` lie within ``margin`` of a wall cell."""
        walls = self.walls.to(state.device)
        out = torch.zeros(state.shape[:-1], dtype=torch.bool, device=state.device)
        for dx in (-self.margin, self.margin):
            for dy in (-self.margin, self.margin):
                rc = self.cell_of(state + torch.tensor([dx, dy], device=state.device))
                out |= walls[rc[..., 0], rc[..., 1]]
        return out

    def cells(self, a: Tensor, b: Tensor) -> Tensor:
        """Shortest-path distance in cells between positions ``a`` and ``b`` ``(..., 2)``, through the maze."""
        lookup = torch.full(self.walls.shape, -1, dtype=torch.long)
        lookup[self.free_cells[:, 0], self.free_cells[:, 1]] = torch.arange(len(self.free_cells))
        lookup, distances = lookup.to(a.device), self.distances.to(a.device)
        ia, ib = (lookup[rc[..., 0], rc[..., 1]] for rc in (self.cell_of(a), self.cell_of(b)))
        if (ia < 0).any() or (ib < 0).any():
            raise ValueError("a position lies inside a wall cell")
        return distances[ia, ib]

    def free(self, n: int, generator: torch.Generator | None = None) -> Tensor:
        """``n`` positions drawn uniformly over the free cells, at least ``margin`` from every wall."""
        out = torch.empty(n, 2)
        todo = torch.ones(n, dtype=torch.bool)
        while todo.any():
            cell = self.free_cells[torch.randint(len(self.free_cells), (n,), generator=generator)]
            candidate = (cell.flip(-1) + torch.rand(n, 2, generator=generator)) * self.cell
            ok = ~self.blocked(candidate) & todo
            out[ok], todo = candidate[ok], todo & ~ok
        return out.to(self.state.device)

    def reset(self, state: Tensor | None = None, generator: torch.Generator | None = None) -> Tensor:
        return super().reset(self.free(self.batch_size, generator) if state is None else state, generator)

    def step(self, action: Tensor) -> Tensor:
        delta = self.max_step * action.clamp(-1, 1).to(self.state) / self.substeps
        for _ in range(self.substeps):
            moved = (self.state + delta).clamp(self.low, self.high)
            self.state = torch.where(self.blocked(moved)[:, None], self.state, moved)
        return self.render()

    def tasks(
        self, generator: torch.Generator | None = None, min_cells: int = 0, max_cells: int | None = None
    ) -> tuple[Tensor, Tensor]:
        """Start and goal states ``(B, 2)`` whose shortest path through the maze is ``min_cells`` to ``max_cells``."""
        if max_cells is None:
            max_cells = int(self.distances.max())
        if not self._within(self.distances, min_cells, max_cells).any():
            raise ValueError(f"no two free cells are {min_cells} to {max_cells} cells apart in this maze")
        start, goal = self.free(self.batch_size, generator), self.free(self.batch_size, generator)
        while (redo := ~self._within(self.cells(start, goal).cpu(), min_cells, max_cells)).any():
            n = int(redo.sum())
            start[redo.to(start.device)] = self.free(n, generator)
            goal[redo.to(goal.device)] = self.free(n, generator)
        return start, goal

    @staticmethod
    def _within(d: Tensor, low: int, high: int) -> Tensor:
        return (d >= low) & (d <= high)

    def collect(self, num_steps: int, generator: torch.Generator | None = None, keep: float = 0.8):
        return super().collect(num_steps, generator, keep)

    def render(self, state: Tensor | None = None) -> Tensor:
        """Images ``(B, 3, size, size)`` in ``[0, 1]``: the point over a light floor, the walls in gray."""
        state = self.state if state is None else state
        if self._wall_sdf is None or self._wall_sdf.device != state.device:
            x, y = grid(self.size, state.device)
            half = (self.cell / 2 + 1 / self.size, self.cell / 2 + 1 / self.size)
            boxes = [
                box(x, y, ((c + 0.5) * self.cell, (r + 0.5) * self.cell), half)
                for r, c in self.walls.nonzero().tolist()
            ]
            self._wall_sdf = union(*boxes) if boxes else torch.ones_like(x)
        return paint(super().render(state), self._wall_sdf, (0.36, 0.36, 0.38), self.size)
