import pytest
import torch
from torch.utils.data import DataLoader

from torch_world import evaluation
from torch_world.datasets import TrajectoryDataset
from torch_world.envs import TwoRooms
from torch_world.losses import SIGReg
from torch_world.models import LeWM
from torch_world.nn import CLSEncoder
from torch_world.planning import CEM
from torch_world.utils import fit


def lewm(action_dim=2):
    encoder = CLSEncoder(img_size=16, patch_size=8, embed_dim=32, depth=1, num_heads=2)
    return LeWM(
        encoder, action_dim, embed_dim=32, depth=1, num_heads=2, head_dim=16, mlp_dim=64, proj_dim=64, sigreg=SIGReg(32)
    )


def test_fit_logs_losses_and_leaves_eval_mode():
    data = TwoRooms(batch_size=16, size=16).collect(8, generator=torch.Generator().manual_seed(0))
    loader = DataLoader(TrajectoryDataset(data, 4), batch_size=32, shuffle=True, drop_last=True)
    model = lewm()
    log = fit(model, loader, epochs=2, clip=1.0)
    assert set(log) == {"loss", "pred", "sigreg"} and len(log["loss"]) == 2 * len(loader)
    assert not model.training


def test_fit_trains_in_mixed_precision():
    data = TwoRooms(batch_size=8, size=16).collect(8, generator=torch.Generator().manual_seed(0))
    loader = DataLoader(TrajectoryDataset(data, 4), batch_size=16, drop_last=True)
    model = lewm()
    log = fit(model, loader, epochs=1, device="cpu", precision="bf16")
    assert all(torch.isfinite(torch.tensor(v)).all() for v in log.values())
    assert all(p.dtype == torch.float32 for p in model.parameters())


def test_fit_rejects_unknown_precision():
    with pytest.raises(ValueError, match="precision"):
        fit(lewm(), [], epochs=1, precision="fp8")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
@pytest.mark.parametrize("precision", [None, "bf16", "fp16"])
def test_fit_moves_cpu_batches_to_cuda(precision):
    data = TwoRooms(batch_size=8, size=16).collect(8, generator=torch.Generator().manual_seed(0))
    loader = DataLoader(TrajectoryDataset(data, 4), batch_size=16, drop_last=True, pin_memory=True)
    model = lewm()
    log = fit(model, loader, epochs=1, clip=1.0, device="cuda", precision=precision)
    assert len(log["loss"]) == len(loader)
    assert next(model.parameters()).device.type == "cuda"


def test_goal_policy_with_and_without_chunks():
    env = TwoRooms(batch_size=4, size=16)
    start, goal = env.tasks(torch.Generator().manual_seed(0))
    planner = CEM(horizon=2, action_dim=2, num_samples=8, num_elites=2, iterations=1, bounds=(-1, 1))
    policy = evaluation.goal_policy(lewm().eval(), planner, env.render(goal))
    assert policy(env.reset(start)).shape == (4, 2)

    chunked = CEM(horizon=2, action_dim=6, num_samples=8, num_elites=2, iterations=1, bounds=(-1, 1))
    policy = evaluation.goal_policy(lewm(6).eval(), chunked, env.render(goal), action_dim=2, execute=1)
    actions = [policy(env.reset(start)) for _ in range(4)]
    assert all(a.shape == (4, 2) for a in actions) and policy.calls == 2


def test_goal_policy_plans_from_recent_frames_and_actions():
    env = TwoRooms(batch_size=4, size=16)
    start, goal = env.tasks(torch.Generator().manual_seed(0))
    seen = []

    def planner(model, z, goal, past_actions=None):
        seen.append((z.size(1), None if past_actions is None else past_actions.shape[1], goal.shape))
        return torch.full((len(z), 2, 2), float(len(seen)))

    goals = torch.stack([env.render(goal), env.render(goal)], 1)
    policy = evaluation.goal_policy(lewm().eval(), planner, goals, context=3)
    obs = env.reset(start)
    actions = [policy(obs) for _ in range(4)]
    assert [s[:2] for s in seen] == [(1, None), (2, 1), (3, 2), (3, 2)]
    assert seen[0][2] == (4, 2, 32)
    assert actions[3].shape == (4, 2) and actions[3][0, 0] == 4
