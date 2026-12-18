import pytest
import torch


def test_pusht_ab_uses_the_same_accepted_episodes_and_goals():
    pytest.importorskip("mujoco")
    from experiments.manipulation.pusht_ab import collect_slot
    from experiments.manipulation.run import cases
    from experiments.manipulation.tasks import PUSH_T, environment

    with environment(PUSH_T) as env:
        seed, (frames, actions, _) = next(cases(env, 500, 0, training=True, min_actions=5))
        sample = collect_slot(env, 0, 500, True)
        assert sample["seed"] == seed
        assert sample["end"] == len(actions)
        assert len(sample["actions"]) == 50
        torch.testing.assert_close(sample["actions"][: len(actions)], actions)
        torch.testing.assert_close(sample["pixels"][: len(frames)], frames)
        assert env.success(sample["states"][None, len(actions)], sample["states"][None, 25]).item()


def test_pusht_balanced_windows_cover_each_horizon_without_crossing_episodes():
    from experiments.manipulation.control import visual_input
    from experiments.manipulation.pusht_ab import BalancedWindows

    def trajectory(offset):
        t = torch.arange(51) + offset
        return t[:, None, None, None].expand(-1, 3, 8, 8).byte(), t[:-1, None].float()

    data = BalancedWindows([trajectory(0), trajectory(100)], chunk=5)
    batch = data.lewam_batch(torch.arange(92))
    steps = (batch["remaining"] * 10).round().long()
    assert set(steps.tolist()) == set(range(1, 11))
    assert torch.bincount(steps)[1:].tolist().count(9) == 8
    start = batch["actions"][:, 0, 0].long()
    assert torch.equal(start // 100, torch.arange(92) // 46)
    assert ((start % 100) + 5 * steps <= 50).all()
    goal = (start + steps * 5)[:, None, None, None].expand(-1, 3, 8, 8).byte()
    torch.testing.assert_close(batch["goal_pixels"], visual_input(goal))


def test_pusht_balanced_windows_validates_lengths_and_supports_variable_long_episodes():
    from experiments.manipulation.control import visual_input
    from experiments.manipulation.pusht_ab import BalancedWindows

    def trajectory(length, offset):
        t = torch.arange(length + 1) + offset
        return t[:, None, None, None].expand(-1, 3, 8, 8).byte(), t[:-1, None].float()

    with pytest.raises(ValueError, match="actions"):
        BalancedWindows([trajectory(30, 0), trajectory(50, 100)], chunk=5)

    data = BalancedWindows([trajectory(50, 0), trajectory(60, 100)], chunk=5)
    batch = data.lewam_batch(torch.arange(len(data.keys)), generator=torch.Generator().manual_seed(0))
    steps = (batch["remaining"] * 10).round().long()
    start = batch["actions"][:, 0, 0].long()
    ep = torch.cat([torch.zeros(46, dtype=torch.long), torch.ones(56, dtype=torch.long)])
    assert torch.equal(start // 100, ep)
    limits = torch.where(ep == 0, 50, 60)
    assert ((start % 100) + 5 * steps <= limits).all()
    goal = (start + steps * 5)[:, None, None, None].expand(-1, 3, 8, 8).byte()
    torch.testing.assert_close(batch["goal_pixels"], visual_input(goal))


def test_pusht_contact_catches_final_substep_touch():
    pytest.importorskip("mujoco")
    from experiments.manipulation.pusht_ab import contacts
    from torch_world.envs import PushT

    with PushT(batch_size=1, size=16, control_dt=0.01) as world:
        world.reset(torch.tensor([[0.0, 0.0159, 0.0, 0.0, 0.0]]))
        assert world.data[0].ncon == 0
        with contacts(world) as touched:
            world.step(torch.tensor([[0.0, -1.0]]))
            assert touched.tolist() == [True]


def test_pusht_rank_supports_robojepa_only_and_custom_horizon():
    pytest.importorskip("mujoco")
    from experiments.manipulation.jepa import STRIDE, video_encoder
    from experiments.manipulation.pusht_ab import Dynamics, collect_slot, rank
    from experiments.manipulation.run import build
    from experiments.manipulation.tasks import PUSH_T, environment
    from torch_world.nn import VideoTokens

    with environment(PUSH_T) as env:
        sample = collect_slot(env, 0, 100, False)
    encoder = VideoTokens(video_encoder(), normalize=True).eval()
    robo = build("robojepa", sample["actions"], encoder, control=True, chunk=STRIDE).eval()
    with Dynamics(4) as world:
        lewam_score, robo_score = rank(world, [sample], 25, (None, robo), "cpu", probe_steps=2)
    assert lewam_score is None
    assert 0 <= robo_score["pairwise_agreement"][0] <= 1 and robo_score["valid_pairs"][0] >= 1


def test_pusht_evaluate_matches_train_and_held_out_horizons_for_arm_b(monkeypatch, tmp_path):
    from contextlib import nullcontext
    from types import SimpleNamespace

    from experiments.manipulation import pusht_ab
    from experiments.manipulation.control import Controller

    seen_horizons = []
    case = {"seed": 7, "pixels": torch.arange(26), "actions": torch.zeros(50, 2)}
    scores = [{"pairwise_agreement": [0.8], "valid_pairs": [10]} for _ in range(2)]
    monkeypatch.setattr(pusht_ab, "Dynamics", lambda batch: nullcontext(SimpleNamespace(batch_size=batch)))
    monkeypatch.setattr(pusht_ab, "rank", lambda *args, **kwargs: scores)
    monkeypatch.setattr(
        pusht_ab,
        "play",
        lambda world, group, horizon, policy, device: (
            seen_horizons.append(horizon),
            [{"success": 0, "steps": 50, "contact_step": 0, "block_mm": 10.0}],
        )[1],
    )
    direct = Controller(object(), 2)
    robo = Controller(object(), 2)
    for arm, expected in (("A", {25, 20}), ("B", {25})):
        seen_horizons.clear()
        pusht_ab.evaluate(
            tmp_path / f"{arm}.csv", [case], [case], direct, robo, "cpu", 1, lambda *a: None, seed=0, arm=arm
        )
        assert set(seen_horizons) == expected


def test_pusht_contact_excludes_walls_and_counts_only_the_first_touch():
    pytest.importorskip("mujoco")
    from experiments.manipulation.pusht_ab import contacts
    from torch_world.envs import PushT

    with PushT(batch_size=2, size=16) as world:
        world.reset(torch.tensor([[0, 0.03, 0, 0, 0], [0.1, 0.1, 0, -0.14, 0]]))
        with contacts(world) as touched:
            world.step(torch.tensor([[0.0, -1.0], [0.0, 0.0]]))
            assert touched.tolist() == [True, False]
            world.step(torch.tensor([[0.0, 1.0], [0.0, 0.0]]))
            assert touched.tolist() == [True, False]


def test_pusht_ab_replays_and_scores_identical_candidate_controls():
    pytest.importorskip("mujoco")
    from experiments.manipulation.pusht_ab import Dynamics, candidates, collect_slot, play
    from experiments.manipulation.tasks import PUSH_T, environment

    with environment(PUSH_T) as env:
        sample = collect_slot(env, 0, 100, False)

    class Expert:
        def episode(self, goal, seed):
            assert torch.equal(goal, sample["pixels"][25:26])
            actions = iter(sample["actions"].split(5))
            return lambda pixels: next(actions)[None]

    with Dynamics(1) as world:
        result = play(world, [sample], 25, Expert(), "cpu")[0]
    assert result["success"] == 1
    assert 0 < result["contact_step"] <= result["steps"] <= 25
    assert result["block_mm"] < 20
    with Dynamics(16) as world:
        actions, costs = candidates(world, sample, 25)
        repeat, scores = candidates(world, sample, 25)
    assert actions.shape == (16, 5, 2)
    torch.testing.assert_close(actions, repeat)
    torch.testing.assert_close(costs, scores)
    assert costs[0] < 1e-5 and costs.max() > 0


def test_pusht_ab_records_are_complete_and_paired():
    import csv
    import math
    from itertools import product
    from pathlib import Path

    from experiments.manipulation.jepa import POLICIES

    path = Path(__file__).parents[1] / "experiments/manipulation/pusht_ab.csv"
    cases = {}
    rankings = {}
    expected = set(product("AB", range(3), POLICIES))
    with path.open() as file:
        for row in csv.DictReader(file):
            key = row["split"], int(row["case"])
            pair = row["start"], row["goal"]
            images, runs = cases.setdefault(key, (pair, set()))
            assert images == pair
            run = row["arm"], int(row["seed"]), row["policy"]
            assert run not in runs
            runs.add(run)
            success, steps = int(row["success"]), int(row["steps"])
            assert success in (0, 1) and 1 <= steps <= 50 and (success or steps == 50)
            assert success <= int(row["contact_step"]) <= steps
            error = float(row["block_mm"])
            assert math.isfinite(error) and error >= 0 and (not success or error < 20)
            score = float(row["agreement"]), int(row["pairs"])
            assert 0 <= score[0] <= 1 and 1 <= score[1] <= 120
            model = run[2].split("_")[0]
            assert rankings.setdefault((key, run[:2], model), score) == score
    assert all(runs == expected for _, runs in cases.values())
    assert len({images[0] for images, _ in cases.values()}) == len(cases) == 200
    assert sum(split == "train" and 0 <= seed < 10000 for split, seed in cases) == 100
    assert sum(split == "held_out" and 20000 <= seed < 30000 for split, seed in cases) == 100
