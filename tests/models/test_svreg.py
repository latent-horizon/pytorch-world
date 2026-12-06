import pytest
import torch
from torch import nn

from torch_world import hub
from torch_world.losses import SIGReg, SVReg, VICReg
from torch_world.models import RegJEPA, SlowSVReg
from torch_world.planning import CEM

SMALL = {"embed_dim": 32, "depth": 1, "num_heads": 2, "head_dim": 8, "mlp_dim": 64}


def encoder():
    return nn.Sequential(nn.Flatten(), nn.Linear(3 * 8 * 8, 32))


def batch(B=16):
    g = torch.Generator().manual_seed(0)
    return torch.randn(B, 4, 3, 8, 8, generator=g), torch.randn(B, 4, 2, generator=g)


@pytest.mark.parametrize(
    "regularizer, per_frame", [(SVReg(64), False), (SIGReg(64), True), (SIGReg(64), False), (VICReg(), False)]
)
def test_any_regularizer_trains_end_to_end(regularizer, per_frame):
    torch.manual_seed(0)
    model = RegJEPA(encoder(), 2, regularizer=regularizer, per_frame=per_frame, lamb=3.0, **SMALL)
    pixels, actions = batch()
    out = model(pixels, actions)
    assert set(out) == {"loss", "pred_loss", "reg_loss"}
    assert torch.allclose(out["loss"], out["pred_loss"] + 3.0 * out["reg_loss"])
    out["loss"].backward()
    assert model.encoder[1].weight.grad.abs().sum() > 0


def test_regularizer_sees_pooled_or_per_frame_latents():
    shapes = []

    def spy(x):
        shapes.append(tuple(x.shape))
        return x.var(-2).mean()

    pixels, actions = batch(8)
    for per_frame in (False, True):
        RegJEPA(encoder(), 2, regularizer=spy, per_frame=per_frame, **SMALL)(pixels, actions)
    assert shapes == [(32, 32), (4, 8, 32)]


def test_slow_svreg_adds_slowness_and_gated_residual():
    torch.manual_seed(0)
    model = SlowSVReg(encoder(), 2, lamb=4.0, regularizer=SVReg(64), **SMALL)
    assert model.num_slow == 4 and model.beta == 0.25
    assert torch.allclose(model.gate, torch.full((32,), 0.1))
    pixels, actions = batch()
    out = model(pixels, actions)
    assert torch.allclose(out["loss"], out["pred_loss"] + 4.0 * out["reg_loss"] + 0.25 * out["slow_loss"])
    out["loss"].backward()
    assert model.gate.grad is not None
    z = model.encode(pixels)
    with torch.no_grad():
        model.gate.zero_()
    assert torch.equal(model.predict(z[:, :3], actions[:, :3]), z[:, :3])


def test_prediction_is_causal():
    torch.manual_seed(0)
    model = SlowSVReg(encoder(), 2, regularizer=SVReg(64), **SMALL).eval()
    z, actions = torch.randn(2, 3, 32), torch.randn(2, 3, 2)
    changed = z.clone()
    changed[:, 2] += 1
    assert torch.allclose(model.predict(z, actions)[:, :2], model.predict(changed, actions)[:, :2], atol=1e-6)


def test_svreg_training_lifts_collapsed_latent():
    torch.manual_seed(0)
    model = RegJEPA(encoder(), 2, regularizer=SVReg(64), **SMALL)
    with torch.no_grad():
        model.encoder[1].weight.mul_(1e-3)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    pixels, actions = batch(64)
    first = model(pixels, actions)["reg_loss"].item()
    for _ in range(50):
        loss = model(pixels, actions)["loss"]
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert model(pixels, actions)["reg_loss"].item() < first / 10


@pytest.mark.parametrize("history", [1, 3])
def test_rollout_and_cem_planning(history):
    torch.manual_seed(0)
    model = SlowSVReg(encoder(), 2, history=history, regularizer=SVReg(64), **SMALL).eval()
    z = model.encode(torch.randn(2, 1, 3, 8, 8))
    assert model.rollout(z, torch.randn(2, 5, 2)).shape == (2, 6, 32)
    goal = model.encode(torch.randn(2, 1, 3, 8, 8))[:, 0]
    plan = CEM(horizon=4, action_dim=2, num_samples=32, num_elites=4, iterations=3, bounds=(-1, 1))(model, z, goal)
    assert plan.shape == (2, 4, 2) and plan.abs().max() <= 1


def test_hub_round_trip(tmp_path):
    spec = {
        "class": "SlowSVReg",
        "kwargs": {
            "encoder": {
                "class": "CLSEncoder",
                "kwargs": {"img_size": 16, "patch_size": 8, "embed_dim": 32, "depth": 1},
            },
            "action_dim": 2,
            "regularizer": {"class": "SVReg", "kwargs": {"num_slices": 64}},
            **SMALL,
        },
    }
    model = hub.build(spec).eval()
    hub.save_pretrained(model, tmp_path, spec)
    loaded = hub.from_pretrained(tmp_path).eval()
    pixels = torch.randn(2, 1, 3, 16, 16)
    assert torch.allclose(model.encode(pixels), loaded.encode(pixels))


def test_zero_weight_ablation_and_custom_regularizer_for_slow_svreg():
    model = RegJEPA(encoder(), 2, regularizer=SVReg(64), lamb=0.0, **SMALL)
    out = model(*batch())
    assert torch.equal(out["loss"], out["pred_loss"])
    slow = SlowSVReg(encoder(), 2, regularizer=VICReg(), **SMALL)
    assert isinstance(slow.regularizer, VICReg) and slow.num_slow == 4
