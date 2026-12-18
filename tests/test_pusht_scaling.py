import pytest
import torch


@pytest.mark.parametrize("name", ["lewam", "robojepa"])
def test_pusht_checkpoints_match_stopping_at_each_budget(tmp_path, name):
    from experiments.manipulation.jepa import train_encoder
    from experiments.manipulation.pusht_ab import BalancedWindows
    from experiments.manipulation.pusht_scaling import load_model
    from experiments.manipulation.run import train

    rng = torch.Generator().manual_seed(3)
    frames = torch.randint(256, (51, 3, 64, 64), generator=rng, dtype=torch.uint8)
    data = BalancedWindows([(frames, torch.rand(50, 2, generator=rng))], chunk=5)
    encoder = train_encoder(data, 1) if name == "robojepa" else None
    checkpoints = {step: tmp_path / f"{step}.pt" for step in (1, 2)}
    train(name, data, 2, encoder, control=True, seed=1, checkpoints=checkpoints, batch_size=4)
    for step, path in checkpoints.items():
        expected, _ = train(name, data, step, encoder, control=True, seed=1, batch_size=4)
        actual = load_model(path, name, data.actions, "cpu")
        assert not actual.training
        torch.testing.assert_close(actual.state_dict(), expected.model.state_dict(), rtol=0, atol=0)


def test_pusht_cem_horizon_keeps_replanning_and_history(monkeypatch):
    from experiments.manipulation.control import Controller
    from torch_world.planning import CEM

    calls = []

    class Model(torch.nn.Linear):
        def encode(self, pixels):
            return pixels

    def plan(self, model, z, goal, past_actions, generator):
        calls.append((self.horizon, self.num_samples, self.num_elites, self.iterations, z.shape[1], past_actions))
        return torch.ones(len(z), self.horizon, self.action_dim)

    monkeypatch.setattr(CEM, "__call__", plan)
    frames = torch.zeros(2, 3, 8, 8)
    for horizon in (2, 5, 10, 20):
        policy = Controller(Model(1, 1), 2, cem_horizon=horizon)
        act = policy.episode(frames, 7)
        for step in range(4):
            assert act(frames).shape == (2, 1, 2)
            assert calls[-1][:5] == (horizon, 32, 6, 3, min(3, step + 1))
        torch.testing.assert_close(calls[-1][-1], torch.ones(2, 2, 2))


def test_pusht_scaling_reuses_baseline_and_changes_only_robojepa_horizon(monkeypatch, tmp_path):
    import csv
    from contextlib import nullcontext
    from types import SimpleNamespace

    from experiments.manipulation import pusht_ab, pusht_scaling
    from experiments.manipulation.jepa import POLICIES

    case = {"seed": 19, "pixels": torch.arange(26), "actions": torch.zeros(50, 2)}
    models = {"robojepa": object(), "lewam": object()}

    def load(path, name, actions, device):
        assert path == tmp_path / f"{name}-1-5000.pt"
        loaded.append(name)
        return models[name]

    def play(world, group, horizon, policy, device):
        assert len(group) == 10
        assert policy.model in models.values()
        assert policy.goal_steps == horizon // 5 or policy.model is models["robojepa"]
        return [{"success": 0, "steps": 50, "contact_step": 0, "block_mm": 20.0}] * 10

    scores = [{"pairwise_agreement": [x] * 10, "valid_pairs": [120] * 10} for x in (0.9, 0.6)]
    monkeypatch.setattr(pusht_scaling, "load_cases", lambda root: ([case], [case] * 10, [case] * 10))
    monkeypatch.setattr(pusht_scaling, "load_model", load)
    monkeypatch.setattr(pusht_ab, "Dynamics", lambda batch: nullcontext(SimpleNamespace(batch_size=batch)))
    monkeypatch.setattr(pusht_ab, "rank", lambda *args, **kwargs: scores)
    monkeypatch.setattr(pusht_ab, "play", play)
    for horizon in (2, 20):
        loaded = []
        path = pusht_scaling.evaluate_curve(tmp_path, tmp_path, 1, 5000, horizon, "cpu")
        assert loaded == (["lewam", "robojepa"] if horizon == 2 else ["robojepa"])
        with path.open() as file:
            rows = list(csv.DictReader(file))
        assert len(rows) == (80 if horizon == 2 else 20)
        assert {r["policy"] for r in rows} == (set(POLICIES) if horizon == 2 else {"robojepa"})
        for r in rows:
            robo = r["policy"] == "robojepa"
            assert r["updates"] == "5000"
            assert r["cem_horizon"] == (str(horizon) if robo else "")
            assert float(r["agreement"]) == (0.6 if robo else 0.9)


def test_real_robojepa_multi_horizon_cem_rollout_runs_unmocked():
    from experiments.manipulation.control import Controller
    from experiments.manipulation.jepa import STRIDE, video_encoder
    from experiments.manipulation.run import build
    from torch_world.nn import VideoTokens

    encoder = VideoTokens(video_encoder(), normalize=True).eval()
    model = build("robojepa", torch.zeros(10, 2), encoder, control=True, chunk=STRIDE).eval()
    frames = torch.randint(256, (2, 3, 64, 64), dtype=torch.uint8, generator=torch.Generator().manual_seed(0))
    for horizon in (2, 10):
        policy = Controller(model, 2, cem_horizon=horizon, cem_samples=4, cem_elites=2, cem_iterations=1)
        act = policy.episode(frames, 5)
        with torch.no_grad():
            action = act(frames)
        assert action.shape == (2, 1, 2) and action.isfinite().all() and action.abs().max() <= 1


def test_pusht_scaling_records_cover_all_budgets_and_the_original_cases():
    import csv
    import math
    from itertools import product
    from pathlib import Path

    from experiments.manipulation.jepa import POLICIES
    from experiments.manipulation.pusht_scaling import BUDGETS, HORIZONS

    folder = Path(__file__).parents[1] / "experiments/manipulation"
    with (folder / "pusht_ab.csv").open() as file:
        pairs = {(r["split"], r["case"]): (r["start"], r["goal"]) for r in csv.DictReader(file) if r["arm"] == "B"}
    assert len(pairs) == 200
    settings = {(u, p, "2" if p == "robojepa" else "") for u, p in product(BUDGETS, POLICIES)}
    settings.update((5000, "robojepa", str(h)) for h in HORIZONS)
    expected = set(product(range(3), pairs, settings))
    with (folder / "pusht_scaling.csv").open() as file:
        for row in csv.DictReader(file):
            case = row["split"], row["case"]
            assert pairs[case] == (row["start"], row["goal"])
            setting = int(row["updates"]), row["policy"], row["cem_horizon"]
            expected.remove((int(row["seed"]), case, setting))
            hit, steps = int(row["success"]), int(row["steps"])
            assert hit in (0, 1) and 1 <= steps <= 50 and (hit or steps == 50)
            assert hit <= int(row["contact_step"]) <= steps
            error = float(row["block_mm"])
            assert math.isfinite(error) and error >= 0 and (not hit or error < 20)
            assert 0 <= float(row["agreement"]) <= 1 and 1 <= int(row["pairs"]) <= 120
    assert not expected
