import pytest
import torch

from torch_world.envs import PointMaze


def test_walls_block_and_corridor_lets_through():
    env = PointMaze("umaze", batch_size=2, size=16)
    env.reset(torch.tensor([[0.3, 0.3], [0.3, 0.7]]))
    for _ in range(6):
        env.step(torch.tensor([[0.0, 1.0], [0.0, -1.0]]))
    assert env.cell_of(env.state).tolist() == [[1, 1], [3, 1]]
    for _ in range(12):
        env.step(torch.tensor([[1.0, 0.0], [1.0, 0.0]]))
    assert env.cell_of(env.state).tolist() == [[1, 3], [3, 3]]
    assert not env.blocked(env.state).any()


def test_cell_distances_follow_the_corridor():
    env = PointMaze("umaze")
    a, b = torch.tensor([[0.3, 0.3]]), torch.tensor([[0.3, 0.7]])
    assert env.cells(a, b).item() == 6 and env.cells(a, a).item() == 0
    medium = PointMaze("medium")
    assert len(medium.free_cells) == 26 and medium.distances.min() >= 0


@pytest.mark.parametrize("layout", ["umaze", "medium"])
def test_tasks_and_collect(layout):
    env = PointMaze(layout, batch_size=32, size=16)
    g = torch.Generator().manual_seed(0)
    start, goal = env.tasks(g, min_cells=3, max_cells=4)
    assert ((env.cells(start, goal) >= 3) & (env.cells(start, goal) <= 4)).all()
    assert not env.blocked(torch.cat([start, goal])).any()
    data = env.collect(12, generator=g)
    assert data["pixels"].shape == (32, 12, 3, 16, 16) and data["actions"].shape == (32, 12, 2)
    assert not env.blocked(data["states"]).any()
    assert env.success(goal, goal).all() and not env.success(start, goal).any()


def test_custom_layout_and_rendering():
    env = PointMaze(("###", "#O#", "###"), size=24)
    assert env.free_cells.tolist() == [[1, 1]]
    image = env.reset(generator=torch.Generator().manual_seed(0))
    assert image.shape == (1, 3, 24, 24)
    assert torch.allclose(image[0, :, 0, 0], torch.tensor([0.36, 0.36, 0.38]), atol=1e-3)
    with pytest.raises(ValueError):
        PointMaze(("##", "#"))


def test_invalid_layouts_and_task_ranges_raise():
    with pytest.raises(ValueError, match="square"):
        PointMaze(("OOOOO", "OOOOO", "OOOOO"))
    env = PointMaze("umaze", batch_size=4)
    with pytest.raises(ValueError, match="cells"):
        env.tasks(min_cells=7)
    with pytest.raises(ValueError, match="cells"):
        env.tasks(min_cells=3, max_cells=2)


def test_layout_without_walls_renders():
    env = PointMaze(("OO", "OO"), size=16)
    assert env.reset(generator=torch.Generator().manual_seed(0)).shape == (1, 3, 16, 16)


def test_cells_rejects_positions_inside_walls():
    env = PointMaze("umaze")
    with pytest.raises(ValueError, match="wall"):
        env.cells(torch.tensor([[0.1, 0.1]]), torch.tensor([[0.3, 0.3]]))
