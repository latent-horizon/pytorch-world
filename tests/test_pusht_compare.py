import csv

import numpy as np
import pytest
import torch


def test_lewm_windows_align_strided_frames_and_zscored_action_chunks():
    from experiments.manipulation.control import visual_input
    from experiments.manipulation.pusht_compare import LeWMWindows

    def trajectory(offset):
        t = torch.arange(21) + offset
        frames = t[:, None, None, None].expand(-1, 3, 8, 8).byte()
        actions = torch.stack([t[:-1].float(), -t[:-1].float()], dim=-1)
        return frames, actions

    data = LeWMWindows([trajectory(0), trajectory(100)], chunk=5, history=3)
    assert len(data) == 12
    frames, actions = data.batch(torch.tensor([0, 5, 6, 11]))
    assert frames.shape == (4, 4, 3, 8, 8) and actions.shape == (4, 4, 10)
    expected = torch.tensor([[0, 5, 10, 15], [5, 10, 15, 20], [100, 105, 110, 115], [105, 110, 115, 120]])
    for i, seq in enumerate(expected):
        target = seq[:, None, None, None].expand(-1, 3, 8, 8).byte()
        torch.testing.assert_close(frames[i], visual_input(target))
    assert actions[:, -1].eq(0).all()
    raw = actions[0, :3].reshape(15, 2) * data.action_std + data.action_mean
    torch.testing.assert_close(raw[:, 0], torch.arange(15, dtype=torch.float32), atol=1e-4, rtol=0)
    with pytest.raises(ValueError, match="actions"):
        LeWMWindows([(torch.zeros(11, 3, 8, 8, dtype=torch.uint8), torch.zeros(10, 2))], chunk=5, history=3)


def test_lewm_controller_buffers_open_loop_chunks_and_replans_for_mpc(monkeypatch):
    from experiments.manipulation.pusht_compare import LeWMController, build_lewm
    from torch_world.planning import CEM

    model = build_lewm(chunk=5, history=3).eval()
    calls = []

    def fake_plan(self, m, z, goal, past_actions=None, generator=None):
        calls.append(
            (self.horizon, self.objective, z.shape[1], None if past_actions is None else past_actions.shape[1])
        )
        return torch.zeros(len(z), self.horizon, self.action_dim)

    monkeypatch.setattr(CEM, "__call__", fake_plan)
    frames = torch.randint(256, (2, 3, 64, 64), dtype=torch.uint8)
    mean, std = torch.zeros(2), torch.ones(2)

    open_loop = LeWMController(model, mean, std, horizon=5, execute=5, context=1)
    act = open_loop.episode(frames, 0)
    for _ in range(6):
        out = act(frames)
        assert out.shape == (2, 5, 2) and out.abs().max() <= 1
    assert calls == [(5, "final", 1, None), (5, "final", 1, None)]

    calls.clear()
    mpc = LeWMController(model, mean, std, horizon=5, execute=1, objective="path", context=3)
    act = mpc.episode(frames, 0)
    for _ in range(4):
        out = act(frames)
        assert out.shape == (2, 5, 2) and out.abs().max() <= 1
    assert calls == [(5, "path", 1, None), (5, "path", 2, 1), (5, "path", 3, 2), (5, "path", 3, 2)]


def test_pusht_compare_trains_probes_and_evaluates_all_three_models_end_to_end(monkeypatch, tmp_path):
    pytest.importorskip("mujoco")
    from experiments.manipulation import pusht_ab
    from experiments.manipulation.pusht_ab import collect_slot
    from experiments.manipulation.pusht_compare import CONTROLLERS, MODELS, evaluate_models, fit_model
    from experiments.manipulation.tasks import PUSH_T, environment

    monkeypatch.setitem(pusht_ab.TASKS, PUSH_T, 10)

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    with environment(PUSH_T) as env:
        for i in range(4):
            training = i < 2
            sample = collect_slot(env, i if training else i - 2, 2, training)
            np.savez(data_dir / f"{i}.npz", **sample)

    out_dir = tmp_path / "out"
    for name in MODELS:
        ckpt, probe = fit_model(
            data_dir, out_dir, 0, name, "cpu", updates=1, encoder_updates=1, batch_size=2, demos=2, starts=2
        )
        assert ckpt.exists()
        assert set(probe["r2"]) == {"px", "py", "bx", "by", "cos", "sin"}
        assert np.isfinite(probe["median_angle_deg"])

    eval_kwargs = {
        "batch": 2,
        "demos": 2,
        "starts": 2,
        "lewam_samples": 2,
        "lewm_samples": 4,
        "lewm_elites": 2,
        "lewm_iters": 1,
        "lewm_mpc_iters": 1,
        "robo_h2_samples": 4,
        "robo_h2_elites": 2,
        "robo_h2_iters": 1,
        "robo_h5_samples": 4,
        "robo_h5_elites": 2,
        "robo_h5_iters": 1,
    }
    csv_path = evaluate_models(data_dir, out_dir, 0, "cpu", **eval_kwargs)
    full_text = csv_path.read_text()
    with csv_path.open() as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 2 * 2 * len(CONTROLLERS)
    assert {r["policy"] for r in rows} == set(CONTROLLERS)
    assert {r["split"] for r in rows} == {"held_out", "train"}
    for row in rows:
        assert int(row["success"]) in (0, 1)
        assert 1 <= int(row["steps"]) <= 10
        assert 0 <= float(row["agreement"]) <= 1 and 1 <= int(row["pairs"]) <= 120

    lines = full_text.splitlines()
    held_out_end = 1 + 2 * len(CONTROLLERS)
    csv_path.write_text("\n".join(lines[: held_out_end + 3]) + "\n0,train,broken")
    evaluate_models(data_dir, out_dir, 0, "cpu", resume=True, **eval_kwargs)
    assert csv_path.read_text() == full_text
    evaluate_models(data_dir, out_dir, 0, "cpu", resume=True, **eval_kwargs)
    assert csv_path.read_text() == full_text


def test_pusht_compare_records_cover_all_models_seeds_and_paired_cases():
    import math
    from itertools import product
    from pathlib import Path

    from experiments.manipulation.pusht_compare import CONTROLLERS

    folder = Path(__file__).parents[1] / "experiments/manipulation"
    with (folder / "pusht_ab.csv").open() as file:
        pairs = {(r["split"], r["case"]): (r["start"], r["goal"]) for r in csv.DictReader(file) if r["arm"] == "B"}
    assert len(pairs) == 200
    expected = set(product(range(3), pairs, CONTROLLERS))
    train_goals = {}
    with (folder / "pusht_compare.csv").open() as file:
        for row in csv.DictReader(file):
            case = row["split"], row["case"]
            assert pairs[case][0] == row["start"]
            if row["split"] == "held_out":
                assert pairs[case][1] == row["goal"]
            else:
                assert train_goals.setdefault(case, row["goal"]) == row["goal"]
            expected.remove((int(row["seed"]), case, row["policy"]))
            hit, steps = int(row["success"]), int(row["steps"])
            assert hit in (0, 1) and 1 <= steps <= 50 and (hit or steps == 50)
            assert hit <= int(row["contact_step"]) <= steps
            error = float(row["block_mm"])
            assert math.isfinite(error) and error >= 0 and (not hit or error < 20)
            assert 0 <= float(row["agreement"]) <= 1 and 1 <= int(row["pairs"]) <= 120
    assert not expected
