import pytest
import torch

from torch_world.models import WorldModel
from torch_world.planning import CEM, GRASP, MPPI, GradientPlanner


class Integrator(WorldModel):
    def predict(self, z, actions):
        return z + actions


def test_cem_reaches_goal_with_linear_dynamics():
    z, goal = torch.zeros(2, 1, 2), torch.tensor([[1.0, -0.5], [-0.3, 0.6]])
    plan = CEM(horizon=4, action_dim=2, num_samples=200, num_elites=20, iterations=8, bounds=(-0.5, 0.5))
    actions = plan(Integrator(), z, goal, generator=torch.Generator().manual_seed(0))
    assert actions.shape == (2, 4, 2)
    assert torch.allclose(actions.sum(1), goal, atol=0.05)


def test_cem_path_objective_moves_first():
    z, goal = torch.zeros(1, 1, 1), torch.ones(1, 1)
    plan = CEM(horizon=3, action_dim=1, num_samples=500, num_elites=20, iterations=10, bounds=(-1, 1), objective="path")
    actions = plan(Integrator(), z, goal, generator=torch.Generator().manual_seed(0))
    assert actions[0, 0, 0] > 0.8 and (actions.sum() - 1).abs() < 0.1


def test_cem_keeps_past_actions_fixed():
    class Recorder(Integrator):
        def rollout(self, z, actions, **cond):
            self.seen = actions
            return super().rollout(z, actions, **cond)

    model = Recorder()
    past = torch.ones(1, 2, 2)
    CEM(horizon=3, action_dim=2, num_samples=10, num_elites=2, iterations=1)(
        model, torch.zeros(1, 3, 2), torch.zeros(1, 2), past
    )
    assert model.seen.shape == (10, 5, 2) and (model.seen[:, :2] == 1).all()


def test_base_rollout_respects_history():
    class LastOnly(WorldModel):
        history = 1

        def predict(self, z, actions):
            assert z.size(1) == 1
            return z + actions

    out = LastOnly().rollout(torch.zeros(1, 1, 1), torch.ones(1, 3, 1))
    assert out.squeeze().tolist() == [0, 1, 2, 3]


def test_receding_horizon_runs_chunks_and_replans():
    from torch_world.planning import RecedingHorizon

    def plan(obs):
        # horizon 3, frameskip 2, action_dim 1: chunk k holds actions (k, k + 0.5)
        steps = torch.tensor([[0.0, 0.5], [1.0, 1.5], [2.0, 2.5]])
        return steps.expand(len(obs), -1, -1)

    policy = RecedingHorizon(plan, action_dim=1, execute=2)
    actions = [policy(torch.zeros(2, 1))[0, 0].item() for _ in range(6)]
    assert actions == [0.0, 0.5, 1.0, 1.5, 0.0, 0.5] and policy.calls == 2


def test_mppi_reaches_goal_latent_with_any_world_model():
    z, goal = torch.zeros(2, 1, 2), torch.tensor([[1.0, -0.5], [-0.3, 0.6]])
    plan = MPPI(horizon=4, action_dim=2, num_samples=256, num_elites=32, num_pi_trajs=0, iterations=8, temperature=100)
    actions = plan(Integrator(), z, goal, generator=torch.Generator().manual_seed(0))
    assert actions.shape == (2, 4, 2) and actions.abs().max() <= 1
    assert (actions.sum(1) - goal).norm(dim=-1).max() < 0.1


class LinearIntegrator(WorldModel):
    """Actions move the first ``action_dim`` latent dims, through an ``nn.Linear`` that ``torch.autocast`` runs in bf16."""

    def __init__(self, dim: int, action_dim: int):
        super().__init__()
        self.net = torch.nn.Linear(dim + action_dim, dim, bias=False)
        with torch.no_grad():
            self.net.weight.copy_(torch.cat([torch.eye(dim), torch.eye(dim, action_dim)], 1))

    def predict(self, z, actions):
        return self.net(torch.cat([z, actions], -1))


def offset_goal_problem():
    # Most of the distance to the goal lies in latent dims no action reaches, so every cost is ~675 plus less than 1;
    # bf16's spacing there is 4 and all candidates tie. Context and goal are bf16, as an encoder under autocast makes them.
    z, goal = torch.zeros(2, 1, 8), torch.full((2, 8), 30.0)
    goal[:, :2] = torch.tensor([[1.5, -1.0], [-0.5, 2.0]])
    return LinearIntegrator(8, 2), z, goal


def test_cem_ranks_costs_in_fp32_under_bf16_autocast():
    model, z, goal = offset_goal_problem()

    def plan(z, goal):
        cem = CEM(horizon=3, action_dim=2, num_samples=200, num_elites=20, iterations=8, bounds=(-1, 1))
        return cem(model, z, goal, generator=torch.Generator().manual_seed(0))

    reference = plan(z, goal)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        mixed = plan(z.bfloat16(), goal.bfloat16())
    assert torch.allclose(reference.sum(1), goal[:, :2], atol=0.05)
    assert torch.allclose(mixed.float().sum(1), goal[:, :2], atol=0.05)


def test_mppi_ranks_costs_in_fp32_under_bf16_autocast():
    model, z, goal = offset_goal_problem()

    def plan(z, goal):
        mppi = MPPI(horizon=3, action_dim=2, num_samples=200, num_elites=20, num_pi_trajs=0, temperature=20.0)
        mppi(model, z, goal, generator=torch.Generator().manual_seed(0))
        return mppi.mean

    reference = plan(z, goal)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        mixed = plan(z.bfloat16(), goal.bfloat16())
    assert torch.allclose(reference.sum(1), goal[:, :2], atol=0.1)
    assert torch.allclose(mixed.sum(1), goal[:, :2], atol=0.1)


@pytest.mark.parametrize(
    "planner",
    [CEM(2, 1, 8, 2, 1), MPPI(2, 1, 8, 2, 0, 1), GRASP(2, 1, iterations=1), GradientPlanner(2, 1, iterations=1)],
)
def test_planners_require_aligned_context_actions(planner):
    z = torch.zeros(2, 2, 1)
    goal = torch.ones(2, 1)
    for past in (None, torch.zeros(2, 2, 1)):
        with pytest.raises(ValueError, match="past_actions"):
            planner(Integrator(), z, goal, past_actions=past)


def test_mppi_scores_the_returned_actions_after_context():
    class Recorder(Integrator):
        def rollout(self, z, actions):
            self.scored = actions
            return super().rollout(z, actions)

    model = Recorder()
    z, goal = torch.zeros(1, 2, 1), torch.ones(1, 1)
    planner = MPPI(3, 1, 64, 8, 0, 3, temperature=100)
    plan = planner(model, z, goal, past_actions=torch.full((1, 1, 1), 0.5), generator=torch.Generator().manual_seed(0))
    assert (model.scored[:, 0] == 0.5).all()
    assert (model.scored[:, 1:] == plan).all((1, 2)).any()
    torch.testing.assert_close(plan.sum(1), goal, atol=0.1, rtol=0)


def test_cem_single_elite_keeps_finite_plan():
    planner = CEM(2, 1, 8, 1, 2)
    plan = planner(Integrator(), torch.zeros(1, 1, 1), torch.ones(1, 1), generator=torch.Generator().manual_seed(0))
    assert plan.isfinite().all()


@pytest.mark.parametrize("num_elites", [1, 64])
def test_mppi_excludes_invalid_candidates_and_rejects_invalid_batches(num_elites):
    class Unstable(Integrator):
        def predict(self, z, actions):
            return (z + actions).masked_fill(actions > 0, torch.nan)

    planner = MPPI(1, 1, 64, num_elites, 0, 1)
    z, goal = torch.zeros(2, 1, 1), torch.ones(2, 1)
    plan = planner(Unstable(), z, goal, generator=torch.Generator().manual_seed(0))
    assert (plan <= 0).all() and (planner.mean <= 0).all()
    goal[1] = torch.nan
    with pytest.raises(ValueError, match="finite"):
        planner(Unstable(), z, goal)


def test_single_frame_rollout_keeps_gradients_and_joins_once(monkeypatch):
    class LastOnly(Integrator):
        history = 1

    cat = torch.cat
    calls = []

    def record(tensors, dim):
        calls.append(len(tensors))
        return cat(tensors, dim=dim)

    monkeypatch.setattr(torch, "cat", record)
    z = torch.zeros(1, 2, 1, requires_grad=True)
    actions = torch.ones(1, 4, 1, requires_grad=True)
    rollout = LastOnly().rollout(z, actions)
    rollout[:, -1].sum().backward()
    assert rollout.flatten().tolist() == [0, 0, 1, 2, 3]
    assert actions.grad.flatten().tolist() == [0, 1, 1, 1]
    assert len(calls) == 1


def test_mppi_rejects_nonfinite_prior_actions_even_with_finite_scores():
    class Prior(Integrator):
        def pi(self, z):
            return z.new_tensor([0.25, torch.nan]).expand(len(z), -1), {}

        def estimate_value(self, z, actions):
            return -(actions[:, 0, 0] - 0.25).abs()

    planner = MPPI(2, 2, num_samples=8, num_elites=1, num_pi_trajs=2, iterations=1)
    plan = planner(Prior(), torch.zeros(2, 1, 2), generator=torch.Generator().manual_seed(0))
    assert plan.isfinite().all() and planner.mean.isfinite().all()


def test_single_frame_rollout_preserves_autocast_promotion():
    class Shifted(LinearIntegrator):
        history = 1

        def predict(self, z, actions):
            return super().predict(z - 0.999, actions)

    model = Shifted(1, 1)
    z, actions = torch.full((1, 1, 1), 2.0), torch.zeros(1, 2, 1)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        expected = z
        for action in actions.split(1, dim=1):
            expected = torch.cat([expected, model.predict(expected[:, -1:], action)], dim=1)
        actual = model.rollout(z, actions)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_cem_can_start_from_demonstrated_controls():
    plan = CEM(horizon=2, action_dim=2, num_samples=8, num_elites=1, iterations=2, keep_mean=True)
    initial = torch.tensor([[[0.3, 0.2], [0.4, -0.3]]])
    actions = plan(Integrator(), torch.zeros(1, 1, 2), initial.sum(1), initial_mean=initial)
    torch.testing.assert_close(actions, initial)
    with pytest.raises(ValueError, match="initial_mean"):
        plan(Integrator(), torch.zeros(1, 1, 2), initial.sum(1), initial_mean=initial[:, :1])
