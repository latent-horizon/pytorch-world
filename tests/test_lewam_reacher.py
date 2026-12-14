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
