import pytest
import torch
from torch import nn

from torch_world.losses import SIGReg
from torch_world.models import DINOWM, LeWM, RoboJEPA


class Patches(nn.Module):
    def __init__(self, dim=16):
        super().__init__()
        self.proj = nn.Conv2d(3, dim, 4, 4)

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)


def lewm():
    encoder = nn.Sequential(nn.Flatten(), nn.Linear(3 * 8 * 8, 32))
    return LeWM(
        encoder,
        action_dim=2,
        embed_dim=32,
        history=3,
        depth=2,
        num_heads=2,
        head_dim=8,
        mlp_dim=64,
        proj_dim=64,
        sigreg=SIGReg(32),
    )


def dinowm():
    return DINOWM(
        Patches(),
        num_patches=4,
        embed_dim=16,
        action_dim=2,
        proprio_dim=2,
        history=3,
        depth=2,
        num_heads=2,
        head_dim=8,
        mlp_dim=32,
    )


def robojepa(**kwargs):
    return RoboJEPA(
        embed_dim=16,
        action_dim=3,
        state_dim=2,
        num_views=2,
        num_embodiments=2,
        predictor_dim=24,
        depth=2,
        num_heads=2,
        **kwargs,
    )


def test_lewm_loss_and_shapes():
    model = lewm()
    pixels, actions = torch.randn(4, 4, 3, 8, 8), torch.randn(4, 4, 2)
    out = model(pixels, actions)
    assert torch.allclose(out["loss"], out["pred_loss"] + 0.09 * out["sigreg_loss"])
    out["loss"].backward()
    assert model.encoder[1].weight.grad is not None
    assert model.encode(pixels).shape == (4, 4, 32)


def test_dinowm_encoder_frozen_and_action_dims_dropped():
    model = dinowm().train()
    assert not model.encoder.training
    z = model.encode(torch.randn(2, 4, 3, 8, 8), torch.randn(2, 4, 2))
    assert z.shape == (2, 4, 4, 26)
    assert model.predict(z[:, :3], torch.randn(2, 3, 2)).shape == (2, 3, 4, 26)
    out = model(torch.randn(2, 4, 3, 8, 8), torch.randn(2, 4, 2), torch.randn(2, 4, 2))
    out["loss"].backward()
    assert all(p.grad is None for p in model.encoder.parameters())
    assert {"visual_loss", "proprio_loss"} <= out.keys()


@pytest.mark.parametrize("name", ["lewm", "dinowm"])
def test_prediction_is_causal(name):
    model = {"lewm": lewm, "dinowm": dinowm}[name]().eval()
    z = model.encode(torch.randn(2, 3, 3, 8, 8), *([torch.randn(2, 3, 2)] if name == "dinowm" else []))
    actions = torch.randn(2, 3, 2)
    pred = model.predict(z, actions)
    z2, a2 = z.clone(), actions.clone()
    z2[:, 2], a2[:, 2] = torch.randn_like(z2[:, 2]), torch.randn_like(a2[:, 2])
    pred2 = model.predict(z2, a2)
    assert torch.allclose(pred[:, :2], pred2[:, :2], atol=1e-5)
    assert not torch.allclose(pred[:, 2], pred2[:, 2])


@pytest.mark.parametrize("name", ["lewm", "dinowm"])
def test_rollout_uses_history_window(name):
    model = {"lewm": lewm, "dinowm": dinowm}[name]().eval()
    z = model.encode(torch.randn(2, 1, 3, 8, 8), *([torch.randn(2, 1, 2)] if name == "dinowm" else []))
    out = model.rollout(z, torch.randn(2, 6, 2))
    assert out.shape[1] == 7 and torch.equal(out[:, :1], z)
    assert model.cost(out, z[:, 0]).shape == (2,)


def test_robojepa_shapes_and_losses():
    model = robojepa(rollout_steps=3)
    z, actions, states = torch.randn(2, 5, 2, 3, 3, 16), torch.randn(2, 5, 3), torch.randn(2, 5, 2)
    out = model(z, actions, states, torch.tensor([0, 1]))
    assert torch.allclose(out["loss"], out["tf_loss"] + out["rollout_loss"])
    out["loss"].backward()
    assert model.action_proj.weight.grad[1].abs().sum() > 0
    assert model.predict(z, actions, states).shape == z.shape


def test_robojepa_causal_window():
    model = robojepa(window=2).eval()
    z, actions, states = torch.randn(1, 4, 2, 3, 3, 16), torch.randn(1, 4, 3), torch.randn(1, 4, 2)
    pred = model.predict(z, actions, states)
    z2 = z.clone()
    z2[:, 0] = torch.randn_like(z2[:, 0])
    pred2 = model.predict(z2, actions, states)
    assert not torch.allclose(pred[:, 1], pred2[:, 1])
    assert torch.allclose(pred[:, 2:], pred2[:, 2:], atol=1e-5)


def test_robojepa_embodiments_use_separate_projections():
    model = robojepa().eval()
    z, actions, states = torch.randn(1, 2, 2, 3, 3, 16), torch.randn(1, 2, 3), torch.randn(1, 2, 2)
    a = model.predict(z, actions, states, torch.tensor([0]))
    b = model.predict(z, actions, states, torch.tensor([1]))
    assert not torch.allclose(a, b)


def test_robojepa_rollout_pads_states():
    model = robojepa().eval()
    z = torch.randn(2, 1, 2, 3, 3, 16)
    out = model.rollout(z, torch.randn(2, 4, 3), torch.randn(2, 1, 2))
    assert out.shape == (2, 5, 2, 3, 3, 16)


def test_robojepa_uses_one_action_per_transition():
    model = robojepa(rollout_steps=3).eval()
    z = torch.randn(2, 4, 2, 3, 3, 16)
    actions = torch.randn(2, 3, 3)
    states = torch.randn(2, 4, 2)
    expected = model(z, torch.cat([actions, torch.zeros_like(actions[:, :1])], 1), states)
    actual = model(z, actions, states)
    for key in expected:
        torch.testing.assert_close(actual[key], expected[key])


def test_robojepa_short_window_rolls_only_available_transitions():
    model = robojepa(rollout_steps=3).eval()
    z = torch.randn(2, 2, 2, 3, 3, 16)
    actions = torch.randn(2, 1, 3)
    states = torch.randn(2, 2, 2)
    losses = model(z, actions, states)
    torch.testing.assert_close(losses["tf_loss"], losses["rollout_loss"])
    torch.testing.assert_close(losses["loss"], losses["tf_loss"])
    with pytest.raises(ValueError, match="transition"):
        model(z, actions[:, :0], states)
    with pytest.raises(ValueError, match="transition"):
        model(z[:, :1], actions, states[:, :1])


def test_robojepa_rejects_empty_rollout():
    with pytest.raises(ValueError, match="rollout_steps"):
        robojepa(rollout_steps=0)


def test_robojepa_rollout_supervises_only_later_targets_and_stops_feedback_gradients(monkeypatch):
    model = robojepa(rollout_steps=3).eval()
    z = torch.randn(1, 4, 2, 3, 3, 16)
    calls = []

    def predict(history, *args):
        result = torch.full_like(history, 10.0 * (len(calls) + 1), requires_grad=True)
        calls.append((history, result))
        return result

    monkeypatch.setattr(model, "predict", predict)
    out = model(z, torch.zeros(1, 3, 3))
    torch.testing.assert_close(out["rollout_loss"], torch.tensor(25.0))
    assert all(not history.requires_grad for history, _ in calls[1:])
    out["rollout_loss"].backward()
    assert calls[0][1].grad is None


def test_robojepa_samples_valid_rollout_prefixes(monkeypatch):
    model = robojepa(rollout_steps=2)
    lengths = []

    def predict(history, *args):
        lengths.append(history.size(1))
        return history

    monkeypatch.setattr(model, "predict", predict)
    with torch.random.fork_rng():
        torch.manual_seed(0)
        for _ in range(20):
            model(torch.randn(1, 5, 2, 3, 3, 16), torch.zeros(1, 4, 3))
    assert set(lengths[1::2]) == {2, 3, 4}


def test_robojepa_normalize_output_matches_encoder_scale_and_keeps_linear_proj():
    model = robojepa(normalize_output=True).eval()
    assert isinstance(model.proj, nn.Linear)
    z = torch.randn(2, 3, 2, 3, 3, 16)
    pred = model.predict(z, torch.randn(2, 3, 3), torch.randn(2, 3, 2))
    torch.testing.assert_close(pred.mean(-1), torch.zeros_like(pred[..., 0]), atol=1e-5, rtol=0)
    torch.testing.assert_close(pred.var(-1, correction=0), torch.ones_like(pred[..., 0]), atol=1e-3, rtol=0)


def test_robojepa_rollout_bounds_context_to_window(monkeypatch):
    model = robojepa(window=3).eval()
    seen = []
    original = model.predict

    def record(z, actions, states=None, embodiment=None):
        seen.append((z.size(1), actions.size(1), None if states is None else states.size(1)))
        return original(z, actions, states, embodiment)

    monkeypatch.setattr(model, "predict", record)
    z = torch.randn(1, 2, 2, 3, 3, 16)
    out = model.rollout(z, torch.randn(1, 7, 3), torch.randn(1, 2, 2))
    assert out.shape == (1, 8, 2, 3, 3, 16)
    assert seen == [(2, 2, 2), (3, 3, 3), (3, 3, 3), (3, 3, 3), (3, 3, 3), (3, 3, 3)]


def test_robojepa_forward_respects_generator_and_learns_action_dynamics():
    torch.manual_seed(0)
    model = RoboJEPA(
        embed_dim=8, action_dim=2, predictor_dim=24, depth=2, num_heads=2, rollout_steps=2, normalize_output=True
    )
    rng = torch.Generator().manual_seed(4)
    z0 = torch.randn(16, 1, 1, 2, 2, 8, generator=rng)
    actions = torch.randn(16, 4, 2, generator=rng)
    delta = torch.zeros(16, 4, 1, 2, 2, 8)
    delta[..., 0] = actions[:, :, 0, None, None, None]
    delta[..., 1] = actions[:, :, 1, None, None, None]
    frames = [z0]
    for t in range(4):
        frames.append(frames[-1] + 0.5 * delta[:, t : t + 1])
    z = torch.nn.functional.layer_norm(torch.cat(frames, dim=1), (8,))

    a = model(z, actions, generator=torch.Generator().manual_seed(7))
    b = model(z, actions, generator=torch.Generator().manual_seed(7))
    torch.testing.assert_close(a["loss"], b["loss"], rtol=0, atol=0)

    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(80):
        out = model(z, actions, generator=rng)
        opt.zero_grad()
        out["loss"].backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        pred = model.predict(z[:, :-1], actions)
        pred_l1 = (pred - z[:, 1:]).abs().mean().item()
        copy_l1 = (z[:, :-1] - z[:, 1:]).abs().mean().item()
        neg_l1 = (model.predict(z[:, :-1], -actions) - z[:, 1:]).abs().mean().item()
    assert pred_l1 < 0.5 * copy_l1
    assert pred_l1 < neg_l1
