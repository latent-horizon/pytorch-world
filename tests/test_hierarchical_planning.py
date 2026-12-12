import pytest
import torch

from tests.models.test_hjepa import hjepa
from tests.models.test_hwm import hwm
from torch_world.planning import CEM
from torch_world.planning.hierarchical import GradientPlanner, HierarchicalPlanner


@pytest.mark.parametrize("build", [hwm, hjepa])
@pytest.mark.parametrize("planner", [CEM, GradientPlanner])
def test_hierarchical_plan_shapes(build, planner):
    model = build().eval()
    macro_dim = model.high.macro_dim
    kwargs = {"num_samples": 16, "iterations": 2, "bounds": (-1, 1)}
    if planner is CEM:
        kwargs["num_elites"] = 4
    hierarchical = HierarchicalPlanner(planner(3, macro_dim, **kwargs), planner(model.stride, 2, **kwargs))
    z, goal = model.encode(torch.randn(2, 1, 3, 8, 8)), model.encode(torch.randn(2, 1, 3, 8, 8))[:, 0]
    actions = hierarchical(model, z, goal, generator=torch.Generator().manual_seed(0))
    assert actions.shape == (2, model.stride, 2) and actions.isfinite().all() and actions.abs().max() <= 1
    assert hierarchical.subgoals.shape == (2, 3, 32)
    assert all(p.grad is None for p in model.parameters())


def test_horizon_shrinks_and_anchors_goal():
    model = hwm().eval()
    high = CEM(3, model.high.macro_dim, num_samples=8, num_elites=2, iterations=1)
    hierarchical = HierarchicalPlanner(high, CEM(model.stride, 2, num_samples=8, num_elites=2, iterations=1), 2)
    z, goal = model.encode(torch.randn(1, 1, 3, 8, 8)), model.encode(torch.randn(1, 1, 3, 8, 8))[:, 0]
    horizons = []
    for _ in range(6):
        hierarchical(model, z, goal)
        horizons.append(hierarchical.subgoals.size(1))
    assert horizons == [3, 3, 2, 2, 1, 1] and high.horizon == 3
    hierarchical.reset()
    assert hierarchical.horizon() == 3


def test_gradient_planner_descends():
    model = hwm().eval()
    z = model.encode(torch.randn(3, 1, 3, 8, 8))
    goal = model.rollout(z, torch.ones(3, 4, 2) * 0.5)[:, -1]
    plan = GradientPlanner(4, 2, num_samples=4, iterations=0)
    start = model.cost(model.rollout(z, plan(model, z, goal, torch.Generator().manual_seed(0))), goal)
    plan.iterations = 40
    end = model.cost(model.rollout(z, plan(model, z, goal, torch.Generator().manual_seed(0))), goal)
    assert (end <= start + 1e-6).all() and (end < start).any()


@pytest.mark.parametrize("low", [CEM(2, 2, 8, 2, 1), GradientPlanner(2, 2, 8, 1)])
def test_hierarchy_passes_history_to_low_planner(low):
    model = hwm().eval()
    high = CEM(1, model.high.macro_dim, num_samples=8, num_elites=2, iterations=1)
    planner = HierarchicalPlanner(high, low)
    z = model.encode(torch.randn(2, 2, 3, 8, 8))
    plan = planner(model, z, z[:, 0], past_actions=torch.ones(2, 1, 2))
    assert plan.shape == (2, 2, 2) and plan.isfinite().all()


def test_hierarchy_reset_clears_child_plans_and_subgoals():
    from torch_world.planning import GRASP, MPPI

    model = hwm().eval()
    high = MPPI(2, model.high.macro_dim, num_samples=8, num_elites=2, num_pi_trajs=0, iterations=1)
    low = GRASP(2, 2, iterations=1, warm_start=1)
    planner = HierarchicalPlanner(high, low)
    z = model.encode(torch.randn(2, 1, 3, 8, 8))
    planner(model, z, z[:, 0], generator=torch.Generator().manual_seed(0))
    assert high.mean is not None and low.plan is not None and planner.subgoals is not None
    planner.reset()
    assert high.mean is None and low.plan is None
    assert planner.calls == 0 and planner.subgoals is None
