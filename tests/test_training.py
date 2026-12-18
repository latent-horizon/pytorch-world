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


def test_fit_preserves_frozen_encoder_statistics():
    from torch_world.models import DINOWM

    norm = torch.nn.BatchNorm2d(1)
    norm.running_mean.fill_(3)
    norm.running_var.fill_(4)
    encoder = torch.nn.Sequential(norm, torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(2))
    model = DINOWM(encoder, 1, 1, 1, history=1, depth=1, num_heads=1, head_dim=8, mlp_dim=8)
    pixels = torch.randn(4, 2, 1, 4, 4)
    before = model.encode(pixels)
    fit(model, [{"pixels": pixels, "actions": torch.randn(4, 2, 1)}], epochs=1)
    torch.testing.assert_close(model.encode(pixels), before)


def test_batchnorm_calibration_preserves_unused_statistics():
    from torch_world.utils import recompute_batchnorm

    norms = torch.nn.ModuleList([torch.nn.BatchNorm1d(2) for _ in range(2)])
    for norm in norms:
        norm.running_mean.fill_(3)
    recompute_batchnorm(norms, [], norms[0])
    assert norms[0].running_mean.tolist() == [3, 3]
    recompute_batchnorm(norms, [torch.ones(4, 2)], norms[0])
    assert norms[0].running_mean.tolist() == [1, 1]
    assert norms[1].running_mean.tolist() == [3, 3]


def test_fp16_overflow_skips_callback_and_loss_record():
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1, 1))

        def forward(self, x):
            return {"loss": (x @ self.weight).float().square().mean()}

    model = Model()
    updates = []
    log = fit(
        model,
        [torch.ones(1, 1), torch.full((1, 1), 0.5)],
        1,
        inputs=lambda x: (x,),
        precision="fp16",
        step=lambda: updates.append(model.weight.item()),
    )
    assert log == {"loss": [0.25]}
    assert len(updates) == 1 and updates[0] < 1


def test_calibration_leaves_explicitly_frozen_norm_in_eval_mode():
    from torch_world.utils import recompute_batchnorm

    model = torch.nn.Sequential(torch.nn.BatchNorm1d(2), torch.nn.BatchNorm1d(2))
    model[0].eval()
    recompute_batchnorm(model, [torch.ones(4, 2)], model)
    assert not model[0].training and model[0].num_batches_tracked == 0
    assert model[1].training and model[1].num_batches_tracked == 1


def test_fit_preserves_eval_encoder_in_training_model():
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = torch.nn.BatchNorm1d(2).requires_grad_(False).eval()
            self.head = torch.nn.BatchNorm1d(2)

        def forward(self, x):
            return {"loss": self.head(self.encoder(x)).square().mean()}

    model = Model()
    fit(model, [torch.arange(8).reshape(4, 2).float()], epochs=1, inputs=lambda x: (x,))
    assert model.encoder.num_batches_tracked == 0
    assert model.head.num_batches_tracked == 1


def test_failed_calibration_restores_batchnorm_buffers():
    from torch_world.utils import recompute_batchnorm

    norm = torch.nn.BatchNorm1d(2, momentum=0.3)
    norm(torch.arange(8).reshape(4, 2).float())
    norm.eval()
    before = {name: value.clone() for name, value in norm.named_buffers()}
    with pytest.raises(ValueError, match="more than 1 value"):
        recompute_batchnorm(norm, [torch.ones(4, 2), torch.ones(1, 2)], norm)
    torch.testing.assert_close(dict(norm.named_buffers()), before)
    assert norm.momentum == 0.3 and not norm.training


def test_calibration_on_eval_model_preserves_frozen_norm_and_eval_dropout():
    from torch_world.utils import recompute_batchnorm

    frozen = torch.nn.BatchNorm1d(2).requires_grad_(False)
    frozen.running_mean.fill_(5.0)
    trainable = torch.nn.BatchNorm1d(2)
    drop = torch.nn.Dropout(0.5)
    drop_training = []

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.frozen = frozen
            self.drop = drop
            self.trainable = trainable

        def forward(self, x):
            drop_training.append(self.drop.training)
            return self.trainable(self.drop(self.frozen(x)))

    model = Net().eval()
    recompute_batchnorm(model, [torch.zeros(4, 2)], model)
    assert frozen.running_mean.tolist() == [5.0, 5.0]
    assert frozen.num_batches_tracked == 0
    assert trainable.num_batches_tracked == 1
    assert drop_training == [False]
    assert not model.training and not frozen.training and not trainable.training


def test_fit_calibrates_batchnorm_with_single_use_iterator():
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = torch.nn.BatchNorm1d(2)
            self.linear = torch.nn.Linear(2, 2)

        def forward(self, x):
            return {"loss": self.linear(self.norm(x)).square().mean()}

    model = Model()
    batches = [torch.full((4, 2), 3.0) + torch.arange(8).reshape(4, 2).float() * 0.1 for _ in range(3)]
    fit(model, iter(batches), epochs=1, inputs=lambda x: (x,))
    expected = torch.cat(batches).mean(0)
    torch.testing.assert_close(model.norm.running_mean, expected, atol=1e-5, rtol=0)
    assert model.norm.num_batches_tracked == 3


def test_fit_cosine_schedule_warms_up_and_decays_lr(monkeypatch):
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.ones(1))

        def forward(self, x):
            return {"loss": (self.w * x).square().mean()}

    lrs = []
    created = []
    original = torch.optim.AdamW

    def capture(*args, **kwargs):
        opt = original(*args, **kwargs)
        created.append(opt)
        return opt

    monkeypatch.setattr(torch.optim, "AdamW", capture)
    model = Model()
    batches = [torch.ones(2, 1) for _ in range(10)]
    fit(
        model,
        batches,
        epochs=1,
        lr=1.0,
        inputs=lambda x: (x,),
        schedule="cosine",
        warmup=2,
        step=lambda: lrs.append(created[0].param_groups[0]["lr"]),
    )
    assert len(lrs) == 10
    assert lrs[0] == pytest.approx(0.5) and lrs[1] == pytest.approx(1.0)
    assert lrs[2] < lrs[1] and lrs[-1] == pytest.approx(0.0, abs=1e-7)
    assert lrs[1:] == sorted(lrs[1:], reverse=True)
    with pytest.raises(ValueError, match="schedule"):
        fit(model, batches, epochs=1, inputs=lambda x: (x,), schedule="linear")
