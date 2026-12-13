import numpy as np
import pytest
import torch
from torch import nn


def test_libero_post_action_alignment(tmp_path):
    h5py = pytest.importorskip("h5py")
    from torch_world.datasets import load_libero

    path = tmp_path / "task.hdf5"
    with h5py.File(path, "w") as file:
        demo = file.create_group("data/demo_2")
        frames = np.arange(4, dtype=np.uint8)[:, None, None, None] * np.ones((4, 2, 2, 3), dtype=np.uint8)
        frames[:, 0] += 10
        demo["obs/agentview_rgb"] = frames
        demo["obs/joint_states"] = np.arange(4)[:, None].repeat(7, axis=1)
        demo["obs/gripper_states"] = np.ones((4, 2))
        demo["actions"] = np.arange(4)[:, None].repeat(7, axis=1)
        demo["rewards"] = [9, 0, 0, 1]
        demo["dones"] = [0, 0, 0, 1]

    data = load_libero(path, 2, size=2)
    assert data["observations"].shape == (1, 4, 3, 2, 2)
    assert data["observations"][0, :, 0, :, 0].tolist() == [[0, 10], [1, 11], [2, 12], [3, 13]]
    assert data["states"].shape == (1, 4, 9)
    assert data["states"][0, :, 0].tolist() == [0, 1, 2, 3]
    assert data["actions"][0, :, 0].tolist() == [1, 2, 3]
    assert data["rewards"].tolist() == [[0, 0, 1]]
    assert data["terminated"].tolist() == [[False, False, True]]
    with h5py.File(path, "a") as file:
        del file["data/demo_2/actions"]
        file["data/demo_2/actions"] = np.zeros((3, 7))
    with pytest.raises(ValueError, match="length"):
        load_libero(path, 2)


def test_libero_intermediate_goal_tracks_demo_without_rewinding():
    from experiments.libero.run import Waypoints

    demos = [torch.arange(30).float()[:, None], torch.arange(100, 130).float()[:, None]]
    path = Waypoints(demos)
    assert path(torch.tensor([[100.0]])).item() == 116
    assert path(torch.tensor([[108.0]])).item() == 124
    assert path(torch.tensor([[102.0]])).item() == 124
    assert path(torch.tensor([[119.0]])).item() == 129
    path.reset()
    assert path(torch.tensor([[0.0]])).item() == 16


def test_libero_windows_do_not_cross_episodes():
    from experiments.libero.run import sample_windows

    torch.manual_seed(0)
    lengths = torch.tensor([13, 18])
    start, episode = sample_windows(lengths, 12, 32, terminal=8)
    assert set(episode.tolist()) == {0, 1}
    assert (start >= 0).all() and (start + 12 < lengths[episode]).all()
    assert torch.equal(start[:8] + 12, lengths[episode[:8]] - 1)


def test_libero_dreamer_transition_targets():
    from experiments.libero.run import chunk_targets

    reward = torch.zeros(26)
    reward[13] = 1
    done = torch.zeros(26, dtype=torch.bool)
    done[[13, 25]] = True
    ids = torch.tensor([[2], [14]]) + torch.arange(12)
    returns, terminated = chunk_targets(ids, reward, done)
    assert returns.tolist() == [[0, 0, 1], [0, 0, 0]]
    assert terminated.tolist() == [[False, False, True], [False, False, True]]


class Encoder(nn.Module):
    def forward_features(self, x):
        return {"x_norm_patchtokens": x.mean((2, 3)).repeat(1, 128)[:, None].expand(-1, 16, -1)}


def test_robojepa_loss_uses_final_libero_frame():
    from experiments.libero.run import train

    pixels = torch.zeros(1, 13, 3, 64, 64, dtype=torch.uint8)
    demo = {"observations": pixels, "actions": torch.zeros(1, 12, 7)}
    _, _, original = train("robojepa", [demo], 1, Encoder())
    pixels[0, -1, 0] = 255
    _, _, changed = train("robojepa", [demo], 1, Encoder())
    assert changed[0] != pytest.approx(original[0])


def test_libero_evaluate_default_render_size():
    pytest.importorskip("libero")
    from experiments.libero.run import evaluate, train
    from torch_world.envs import make

    demo = {
        "observations": torch.zeros(1, 5, 3, 64, 64, dtype=torch.uint8),
        "states": torch.zeros(1, 5, 9),
        "actions": torch.zeros(1, 4, 7),
    }
    model, targets, _ = train("lewam", [demo], 1)
    with make("LIBERO/goal/0", max_episode_steps=1) as env:
        scores = evaluate(env, model, targets, [1000])
        assert scores["lengths"].tolist() == [1]


@pytest.mark.parametrize("name", ["lewam", "robojepa", "dreamerv3"])
def test_libero_model_update_and_policy_reset(name):
    from types import SimpleNamespace

    from experiments.libero.run import Policy, train

    robot = SimpleNamespace(_ref_joint_pos_indexes=list(range(7)), _ref_gripper_joint_pos_indexes=[7, 8])
    lane = SimpleNamespace(robots=[robot], sim=SimpleNamespace(data=SimpleNamespace(qpos=np.zeros(9))))
    env = SimpleNamespace(batch_size=1, envs=[lane], render_frame=lambda: torch.zeros(1, 3, 64, 64))
    episodes = [
        {
            "observations": torch.randint(256, (1, n, 3, 64, 64), dtype=torch.uint8),
            "states": torch.randn(1, n, 9),
            "actions": torch.rand(1, n - 1, 7) * 2 - 1,
            "rewards": torch.arange(n - 1)[None].eq(n - 2).float(),
            "terminated": torch.arange(n - 1)[None].eq(n - 2),
        }
        for n in (14, 19)
    ]
    model, targets, losses = train(name, episodes, 1, Encoder())
    assert len(losses) == 1 and np.isfinite(losses[0])
    policy = Policy(model, targets, env)
    with torch.no_grad():
        torch.manual_seed(3)
        first = policy(None)
        assert first.shape == (1, 7) and first.abs().max() <= 1
        for _ in range(4):
            policy(None)
        policy.reset()
        torch.manual_seed(3)
        assert torch.equal(first, policy(None))


def test_libero_paired_episode_results():
    import csv
    from pathlib import Path

    folder = Path(__file__).resolve().parents[1] / "experiments" / "libero"
    with (folder / "results.csv").open() as file:
        tasks = {row["task"]: row for row in csv.DictReader(file)}
    with (folder / "episodes.csv").open() as file:
        episodes = list(csv.DictReader(file))

    assert len(tasks) == 130 and len(episodes) == 390
    models = ("lewam", "robojepa", "dreamerv3")
    policies = (*models, "baseline_lewam", "baseline_robojepa", "baseline_dreamerv3", "three_frame_robojepa")
    for task, summary in tasks.items():
        starts = [row for row in episodes if row["task"] == task]
        assert len(starts) == len({row["start"] for row in starts}) == 3
        assert {row["seed"] for row in starts} == set(summary["seeds"].split())
        for name in models:
            assert sum(int(row[name]) for row in starts) == int(summary[name])
        for row in starts:
            assert row["cap"] == summary["cap"]
            for policy in policies:
                assert row[policy] in {"0", "1"}
                steps = int(row[f"{policy}_steps"])
                assert 0 < steps <= int(row["cap"])
                assert row[policy] == "1" or steps == int(row["cap"])
