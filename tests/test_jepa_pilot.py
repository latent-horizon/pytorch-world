import pytest
import torch


def test_jepa_trains_video_encoder_before_freezing_it(monkeypatch):
    from experiments.manipulation.jepa import train_encoder
    from experiments.manipulation.run import Windows, train
    from torch_world.models import VJEPA21

    rng = torch.Generator().manual_seed(0)
    frames = torch.randint(256, (10, 3, 64, 64), generator=rng, dtype=torch.uint8)
    data = Windows([(frames, torch.randn(9, 2, generator=rng))])
    updates = []
    original = VJEPA21.update_target

    def track(self, momentum):
        before = self.target_encoder.patch_embed.proj.weight.clone()
        original(self, momentum)
        updates.append(not torch.equal(before, self.target_encoder.patch_embed.proj.weight))

    monkeypatch.setattr(VJEPA21, "update_target", track)
    encoder = train_encoder(data, 2)
    assert updates == [True, True]
    assert not encoder.training and not any(p.requires_grad for p in encoder.parameters())
    before = encoder(frames[:2])
    policy, loss = train("robojepa", data, 1, encoder, control=True)
    assert policy.model.encoder is encoder and torch.isfinite(torch.tensor(loss))
    torch.testing.assert_close(encoder(frames[:2]), before, rtol=0, atol=0)


def test_jepa_video_encoder_uses_fine_8x8_grid_and_temporal_masking():
    from experiments.manipulation.jepa import video_encoder

    encoder = video_encoder()
    assert encoder.grid == (2, 8, 8)
    tokens = encoder(torch.randn(2, 3, 2, 64, 64, generator=torch.Generator().manual_seed(0)))
    assert tokens.shape == (2, 64, 192)
    assert not torch.allclose(tokens[0], tokens[1])


def test_jepa_train_encoder_warms_context_coeff_and_uses_temporal_mask(monkeypatch):
    from experiments.manipulation.jepa import train_encoder
    from experiments.manipulation.run import Windows
    from torch_world.models import VJEPA21

    rng = torch.Generator().manual_seed(0)
    frames = torch.randint(256, (10, 3, 64, 64), generator=rng, dtype=torch.uint8)
    data = Windows([(frames, torch.randn(9, 2, generator=rng))])
    coeffs = []
    original = VJEPA21.forward

    def record(self, x, masks_enc, masks_pred, context_coeff=None):
        coeffs.append(context_coeff)
        return original(self, x, masks_enc, masks_pred, context_coeff=context_coeff)

    monkeypatch.setattr(VJEPA21, "forward", record)
    train_encoder(data, 4, seed=0)
    assert coeffs[0] == 0.0 and coeffs[-1] == pytest.approx(0.5)
    assert coeffs == sorted(coeffs) and coeffs[0] < coeffs[-1]


def test_scratch_models_use_native_normalization_and_high_resolution_encoder():
    from experiments.manipulation.run import build
    from torch_world.models import VJEPA21Encoder
    from torch_world.nn import VideoTokens

    lewam = build("lewam", torch.randn(10, 2), None, control=True).eval()
    assert lewam.encoder.crop_size == 58
    fmap = lewam.encoder.kp_conv(lewam.encoder.trunk(lewam.encoder.crop(torch.zeros(1, 3, 64, 64))))
    assert min(fmap.shape[-2:]) >= 4

    encoder = VideoTokens(VJEPA21Encoder(img_size=16, patch_size=8, embed_dim=32, depth=4, num_heads=4, num_frames=2))
    robo = build("robojepa", torch.randn(10, 2), encoder, control=True)
    assert isinstance(robo.proj, torch.nn.Linear) and robo.normalize_output


def test_jepa_pilot_trains_once_without_hub_or_saved_weights(monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace

    from experiments.manipulation import jepa
    from experiments.manipulation.tasks import PUSH_T

    def reject(*args, **kwargs):
        pytest.fail("Unexpected external weights")

    def demonstrate(env, seed, **kwargs):
        rng = torch.Generator().manual_seed(seed)
        frames = torch.randint(256, (11, 3, 64, 64), dtype=torch.uint8, generator=rng)
        return frames, torch.randn(10, env.action_dim, generator=rng), None

    monkeypatch.setattr(torch.hub, "load", reject)
    monkeypatch.setattr(torch, "load", reject)
    monkeypatch.setattr(jepa, "environment", lambda task: nullcontext(SimpleNamespace(action_dim=2)))
    monkeypatch.setattr("experiments.manipulation.run.demonstrate", demonstrate)
    policies = {}

    def inspect(env, seed, demo, controller, device):
        policies.setdefault(seed, []).append(controller)
        return {"start": str(seed), "goal": str(seed + 1), "success": 0, "reward": 0.0, "steps": 50}

    monkeypatch.setattr("experiments.manipulation.run.rollout", inspect)
    rows = jepa.run(PUSH_T, demos=3, updates=1, encoder_updates=1, starts=2)
    assert len(rows) == 8 and len(policies) == 2
    assert {r["policy"] for r in rows} == {"lewam", "lewam_best_of_32", "lewam_gradient", "robojepa"}
    for direct, best, gradient, robo in policies.values():
        assert direct.model is best.model is gradient.model
        assert direct.goal_steps == best.goal_steps == gradient.goal_steps == 5
        assert direct.planner is None
        assert best.planner.num_samples == gradient.planner.num_samples == 32
        assert (best.planner.refinement_steps, gradient.planner.refinement_steps) == (0, 5)
        assert robo.model.encoder.model.embed_dim == robo.model.embed.in_features


@pytest.mark.parametrize("steps", [0, 5])
def test_lewam_search_uses_strided_history_and_restarts(steps):
    from experiments.manipulation.control import Controller
    from experiments.manipulation.run import build
    from torch_world.planning import LeWAMHorizonPlanner

    model = build("lewam", torch.randn(8, 2), None, control=True).eval()
    calls = []

    class Planner(LeWAMHorizonPlanner):
        def __call__(self, model, z, goal, **kwargs):
            calls.append((kwargs["steps_to_goal"].item(), kwargs["history_pad"].tolist(), z.clone()))
            return super().__call__(model, z, goal, **kwargs)

    controller = Controller(model, 2, goal_steps=2, planner=Planner(num_samples=2, refinement_steps=steps))
    frames = torch.randint(256, (3, 3, 64, 64), dtype=torch.uint8)
    with torch.no_grad():
        act = controller.episode(frames[-1:], 7)
        first = act(frames[:1])
        second = act(frames[1:2])
        again = controller.episode(frames[-1:], 7)(frames[:1])
    assert first.shape == second.shape == (1, 4, 2)
    assert first.abs().max() <= 1 and second.abs().max() <= 1
    torch.testing.assert_close(first, again)
    assert [(n, pad) for n, pad, _ in calls] == [(2, [[True, False]]), (1, [[False, False]]), (2, [[True, False]])]
    torch.testing.assert_close(calls[0][2][:, 1], calls[1][2][:, 0])


def test_scratch_pusht_uses_five_controls_per_dynamics_step():
    from experiments.manipulation.run import Windows, train

    pixels = torch.arange(11, dtype=torch.uint8)[:, None, None, None].expand(-1, 3, 64, 64)
    data = Windows([(pixels, torch.randn(10, 2))], chunk=5)
    batch = data.lewam_batch(torch.tensor([0, 5]))
    torch.testing.assert_close(batch["history_pixels"][1, 1], batch["future_pixels"][0, 0])
    assert batch["actions"].shape == (2, 10, 2)
    assert batch["action_valid"].sum(1).tolist() == [10, 5]
    policy, _ = train("lewam", data, 1, control=True)
    assert policy.model.frameskip == 5 and policy.model.chunk_size == 10


def test_scratch_robojepa_keeps_predictions_in_normalized_feature_space():
    from experiments.manipulation.run import build
    from torch_world.models import VJEPA21Encoder
    from torch_world.nn import VideoTokens

    encoder = VideoTokens(VJEPA21Encoder(img_size=16, patch_size=8, embed_dim=32, depth=4, num_heads=4, num_frames=2))
    model = build("robojepa", torch.randn(10, 2), encoder, control=True).eval()
    z = model.encode(torch.rand(2, 2, 3, 16, 16))
    prediction = model.predict(z, torch.randn(2, 2, 2))
    torch.testing.assert_close(prediction.mean(-1), torch.zeros_like(prediction[..., 0]), atol=1e-5, rtol=0)
    torch.testing.assert_close(prediction.var(-1, correction=0), torch.ones_like(prediction[..., 0]), atol=1e-3, rtol=0)


def test_scratch_pusht_records_all_paired_episodes():
    import csv
    import math
    from pathlib import Path

    from experiments.manipulation.jepa import POLICIES
    from experiments.manipulation.tasks import PUSH_T, TASKS

    path = Path(__file__).parents[1] / "experiments/manipulation/jepa.csv"
    with path.open() as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == len({(row["start"], row["goal"]) for row in rows}) == 100
    assert {int(row["seed"]) % 100 for row in rows} == set(range(100))
    for row in rows:
        assert row["task"] == PUSH_T and int(row["reference_steps"]) == 25
        assert 20000 <= int(row["seed"]) < 30000
        for policy in POLICIES:
            success = int(row[f"{policy}_success"])
            steps = int(row[f"{policy}_steps"])
            assert success in (0, 1) and math.isfinite(float(row[f"{policy}_reward"]))
            assert 1 <= steps <= TASKS[PUSH_T] and (success or steps == TASKS[PUSH_T])
