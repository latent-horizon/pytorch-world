import numpy as np
import pytest


def test_reacher_joint_error_wraps_only_the_shoulder_and_requires_both_joints():
    from experiments.manipulation.lewam_reacher import joint_error

    goal = np.array([-np.pi + 0.01, 2.7])
    poses = np.array([[np.pi - 0.01, 2.67], [goal[0], -2.7], [goal[0] + 0.08, goal[1]]])
    np.testing.assert_allclose(joint_error(poses, goal), [0.03, 5.4, 0.08])


def test_reacher_hits_include_both_substeps_and_exclude_post_terminal_controls():
    from experiments.manipulation.lewam_reacher import first_hits

    errors = np.array([[0.2, 0.15, 0.04, 0.3], [0.10, 0.05, 0.01, 0.0], [0.5, 0.4, 0.2, 0.19]])
    np.testing.assert_array_equal(first_hits(errors, np.array([2, 1, 2])), [[2, 2, 1], [0, 1, 1], [0, 0, 2]])


def test_reacher_rollouts_pair_each_plan_with_its_start_and_repeat_controls():
    mujoco = pytest.importorskip("mujoco")
    from experiments.manipulation.lewam_reacher import simulate

    model = mujoco.MjModel.from_xml_string("""
        <mujoco>
          <option gravity="0 0 0"/>
          <worldbody><body><joint name="a"/><joint name="b" axis="0 1 0"/><geom size="0.1"/></body></worldbody>
          <actuator><motor joint="a"/><motor joint="b"/></actuator>
        </mujoco>
    """)
    qpos = np.array([[0.0, 0.0], [0.4, 0.6]])
    qvel = np.array([[1.0, 0.0], [0.0, -1.0]])
    actions = np.zeros((2, 3, 5, 2))
    actions[:, 1, :, 0] = 0.5
    actions[:, 2, :, 1] = -0.5
    simulated = simulate(model, qpos, qvel, actions)
    assert simulated.shape == (2, 3, 10, 2)
    for i, plans in enumerate(actions):
        for j, plan in enumerate(plans):
            data = mujoco.MjData(model)
            data.qpos[:] = qpos[i]
            data.qvel[:] = qvel[i]
            for step in range(10):
                data.ctrl[:] = plan[step // 2]
                mujoco.mj_step(model, data)
                np.testing.assert_allclose(simulated[i, j, step], data.qpos)


def test_reacher_records_keep_easy_reward_separate_for_each_replanning_interval():
    from experiments.manipulation.lewam_reacher import records
    from experiments.manipulation.lewam_suite import MODES

    batch = {"index": np.array([14, 17])}
    results = [
        (task, mode, interval, [[30, 12, 5], [0, 0, 42]] if task == "qpos_match" else [0, interval])
        for task in ("qpos_match", "easy")
        for mode in MODES
        for interval in (1, 5)
    ]
    rows = records(batch, 42, results)
    assert len(rows) == 12
    for row in rows:
        assert row["hit_0.05"] == (30 if row["index"] == 14 else 0)
        assert row["hit_0.20"] == (5 if row["index"] == 14 else 42)
        assert row["easy_reward"] == (0 if row["index"] == 14 else row["interval"])
    with pytest.raises(ValueError, match="Missing"):
        records(batch, 42, results[:-1])


def test_reacher_diagnostics_use_paired_suite_starts():
    import csv
    from pathlib import Path

    from experiments.manipulation.lewam_suite import MODES, SEEDS

    root = Path(__file__).parents[1] / "experiments/manipulation"
    with (root / "lewam_suite.csv").open() as file:
        reacher = [r for r in csv.DictReader(file) if r["task"] == "reacher"]
    for seed in SEEDS:
        baseline = [r for r in reacher if int(r["seed"]) == seed]
        starts = [r["index"] for r in baseline]
        with (root / f"reacher/candidates-{seed}.csv").open() as file:
            candidates = list(csv.DictReader(file))
        with (root / f"reacher/outcomes-{seed}.csv").open() as file:
            outcomes = list(csv.DictReader(file))
        assert [(r["index"], int(r["candidate"])) for r in candidates] == [
            (index, i) for index in starts for i in range(32)
        ]
        for row in candidates:
            for key in ("error_5", "error_25", "cost_5", "cost_25"):
                value = float(row[key])
                assert np.isfinite(value) and value >= 0
        assert len(outcomes) == len(starts) * len(MODES) * 2
        for mode in MODES:
            for interval in (1, 5):
                rows = [r for r in outcomes if r["controller"] == mode and int(r["interval"]) == interval]
                assert [r["index"] for r in rows] == starts
                if interval == 5:
                    assert [int(r["hit_0.05"]) for r in rows] == [
                        int(r[f"{mode}_steps"]) * int(r[f"{mode}_success"]) for r in baseline
                    ]
        for row in candidates + outcomes:
            assert int(row["seed"]) == seed
        for row in outcomes:
            assert 0 <= float(row["easy_reward"]) <= 100
            hits = [int(row[k]) for k in ("hit_0.05", "hit_0.10", "hit_0.20")]
            assert all(0 <= t <= 50 for t in hits)
            strict, medium, loose = (t or 51 for t in hits)
            assert loose <= medium <= strict


def test_joint_head_splits_disjoint_episodes_and_fixed_frames():
    from experiments.manipulation.lewam_reacher_head import split_rows

    ids = np.repeat([1, 2, 4, 5, 7, 8, 9, 10], 9)
    train, valid = split_rows(ids, [2, 4, 4], train=4, valid=2, frames=5)
    assert train.shape == (4, 5) and valid.shape == (2, 5)
    rows = np.concatenate((train, valid))
    assert np.all(np.diff(rows, axis=1) > 0)
    assert np.all(ids[rows] == ids[rows[:, :1]])
    assert set(ids[rows[:, 0]]) == {1, 5, 7, 8, 9, 10}
    np.testing.assert_array_equal(train, split_rows(ids, [4, 2], train=4, valid=2, frames=5)[0])


def test_joint_head_scores_predicted_poses_with_wrapped_shoulder_and_limited_wrist():
    import torch

    from experiments.manipulation.lewam_reacher_head import JointHead

    head = JointHead(3)
    head.net = torch.nn.Identity()
    q = torch.tensor([[np.pi - 0.01, 1.5], [0, 2.7]])
    g = torch.tensor([[-np.pi + 0.01, 1.5], [0, -2.7]])
    predicted = head.targets(q).requires_grad_()
    goal = head.targets(g)
    cost = head.cost(predicted, goal)
    torch.testing.assert_close(cost, torch.tensor([0.02**2, 5.4**2]))
    cost.sum().backward()
    assert torch.isfinite(predicted.grad).all() and predicted.grad.abs().sum() > 0


def test_joint_head_examples_keep_pixels_and_labels_aligned():
    from experiments.manipulation.lewam_reacher_head import training_data

    episodes = np.repeat(np.arange(550), 70)
    indices = np.arange(len(episodes))
    data = {
        "ep_idx": episodes,
        "pixels": (indices % 256).astype(np.uint8)[:, None, None, None],
        "qpos": np.stack((indices, episodes), axis=1),
    }
    examples = training_data(data, [7, 8, 9])
    rows = examples["index"].ravel()
    assert examples["train_size"] == 512 * 64
    assert len(rows) == (512 + 32) * 64
    assert not np.intersect1d(examples["episode"], [7, 8, 9]).size
    np.testing.assert_array_equal(examples["pixels"], data["pixels"][rows])
    np.testing.assert_array_equal(examples["qpos"], data["qpos"][rows])


def test_reacher_planning_excludes_head_episodes_and_reproduces_baseline():
    import csv
    from itertools import product
    from pathlib import Path

    from experiments.manipulation.lewam_suite import SEEDS

    root = Path(__file__).parents[1] / "experiments/manipulation"
    with (root / "lewam_suite.csv").open() as file:
        baseline = {(r["seed"], r["index"]): r for r in csv.DictReader(file) if r["task"] == "reacher"}
    with (root / "reacher/head.csv").open() as file:
        head = list(csv.DictReader(file))
    assert len(head) == len({r["episode"] for r in head}) == 544
    assert sum(r["split"] == "train" for r in head) == 512
    assert sum(r["split"] == "validation" for r in head) == 32
    assert {r["episode"] for r in head}.isdisjoint(r["episode"] for r in baseline.values())
    for row in head:
        assert 0 <= int(row["within_0.05"]) <= int(row["frames"]) == 64
        assert np.isfinite(float(row["mean_error"]))
    for seed in SEEDS:
        with (root / f"reacher/planning-{seed}.csv").open() as file:
            rows = list(csv.DictReader(file))
        starts = [index for s, index in baseline if s == str(seed)]
        variants = product(("5", "10", "25"), ("best_of_32", "gradient"), ("latent", "joint"), starts)
        assert [(r["horizon"], r["controller"], r["score"], r["index"]) for r in rows] == list(variants)
        for row in rows:
            assert int(row["seed"]) == seed
            hit, steps = int(row["success"]), int(row["steps"])
            assert hit in (0, 1) and 1 <= steps <= 50 and (hit or steps == 50)
            if row["horizon"] == "25" and row["score"] == "latent":
                prior = baseline[row["seed"], row["index"]]
                for key in ("success", "steps"):
                    assert row[key] == prior[f"{row['controller']}_{key}"]


def test_reacher_defaults_to_five_action_gradient_planning_with_original_countdown(monkeypatch):
    from experiments.manipulation import lewam_reacher as reacher

    def policy(weights, offset, seed, mode, reference, *, planner):
        assert (offset, seed, mode, reference) == (25, 100, "gradient", False)
        return planner

    monkeypatch.setattr(reacher.suite, "policy", policy)
    weights = ({"fs": 5, "H_max": 10}, None, None)
    short = reacher.planning_policy(weights, 25, 100)
    baseline = reacher.planning_policy(weights, 25, 100, horizon=25)
    assert short.rollout_limit == 1 and baseline.rollout_limit == 5
    for planner in (short, baseline):
        assert planner.goal_cost is None and planner.refinement_steps == 5
        assert planner.noise_horizon == 5 and planner.horizon == 10
    with pytest.raises(ValueError):
        reacher.planning_policy(weights, 25, 100, horizon=7)


def test_reacher_confirmation_draws_exclude_prior_episodes_across_seeds():
    from experiments.manipulation.lewam_reacher import confirmation_batches

    episodes = np.repeat(np.arange(800), 26)
    data = {"step_idx": np.tile(np.arange(26), 800), "ep_idx": episodes}
    for key in ("pixels", "qpos", "qvel", "target_pos"):
        data[key] = np.arange(len(episodes))
    batches = list(confirmation_batches(data, 25, set(range(200))))
    assert [seed for seed, _ in batches] == [100, 101, 102]
    ids = np.concatenate([batch["episode"] for _, batch in batches])
    assert len(ids) == len(set(ids)) == 150 and ids.min() >= 200
    for _, batch in batches:
        np.testing.assert_array_equal(batch["pixels"][:, 1], batch["index"] + 25)


def test_reacher_confirmation_records_are_fresh_and_paired():
    import csv
    from pathlib import Path

    from experiments.manipulation.lewam_reacher import CONFIRMATION_SEEDS, prior_episodes
    from experiments.manipulation.lewam_suite import CASES

    path = Path(__file__).parents[1] / "experiments/manipulation/reacher/confirmation.csv"
    with path.open() as file:
        rows = list(csv.DictReader(file))
    assert [int(r["seed"]) for r in rows] == [s for s in CONFIRMATION_SEEDS for _ in range(CASES)]
    episodes = {int(r["episode"]) for r in rows}
    assert len(episodes) == len(rows) and episodes.isdisjoint(prior_episodes())
    assert len({r["index"] for r in rows}) == len(rows)
    for row in rows:
        assert row["task"] == "reacher"
        assert len(bytes.fromhex(row["start"])) == len(bytes.fromhex(row["goal"])) == 8
        for horizon in (5, 25):
            hit = int(row[f"gradient_{horizon}_success"])
            steps = int(row[f"gradient_{horizon}_steps"])
            assert hit in (0, 1) and 1 <= steps <= 50 and (hit or steps == 50)
