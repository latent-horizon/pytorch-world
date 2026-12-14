import pytest
import torch


def test_manipulation_windows_include_last_transition_without_crossing_resets():
    from experiments.manipulation.run import Windows

    def demo(start, length):
        frames = torch.arange(start, start + length + 1)
        return frames[:, None, None, None].expand(-1, 3, 4, 4).byte(), frames[:-1, None].float()

    data = Windows([demo(0, 4), demo(100, 6)])
    pixels, actions, goal = data.batch(torch.arange(4))
    assert pixels[:, :, 0, 0, 0].tolist() == [[i + j for j in range(5)] for i in (0, 100, 101, 102)]
    torch.testing.assert_close(actions[:, :, 0], pixels[:, :-1, 0, 0, 0].float())
    assert goal[:, 0, 0, 0].tolist() == [4, 106, 106, 106]
    with pytest.raises(ValueError):
        Windows([demo(0, 3)])


def test_manipulation_split_covers_all_cube_tasks():
    from experiments.manipulation.tasks import TASKS, task_id
    from torch_world.envs import get_spec

    assert len(TASKS) == 5
    assert all(get_spec(name).id == name for name in TASKS)
    assert [task_id(i) for i in range(10000, 10100)].count(1) == 20
    assert set(map(task_id, range(10000, 10100))) == {1, 2, 3, 4, 5}


def test_manipulation_paired_starts_and_goals():
    from experiments.manipulation.run import verify_pairs

    rows = [{"seed": 4, "start": "a", "goal": "x", "policy": p} for p in ("a", "b")]
    verify_pairs(rows, ["a", "b"], [4])
    for field in ("start", "goal", "policy", "seed"):
        with pytest.raises(ValueError):
            verify_pairs([rows[0], {**rows[1], field: "a" if field == "policy" else "wrong"}], ["a", "b"], [4])
    with pytest.raises(ValueError):
        verify_pairs(rows * 2, ["a", "b"], [4])


class Backbone(torch.nn.Module):
    def forward_features(self, x):
        patches = torch.nn.functional.adaptive_avg_pool2d(x, 4).flatten(2).transpose(1, 2)
        return {"x_norm_patchtokens": patches.repeat(1, 1, 128)}


@pytest.mark.parametrize("name", ["lewam", "robojepa", "dreamerv3", "bc"])
def test_manipulation_policy_update_and_rollout(name):
    from experiments.manipulation.run import Windows, train

    rng = torch.Generator().manual_seed(0)
    pixels = torch.randint(256, (10, 3, 64, 64), generator=rng, dtype=torch.uint8)
    actions = torch.rand(9, 2, generator=rng) * 2 - 1
    data = Windows([(pixels, actions)])
    policy, loss = train(name, data, 1, Backbone())
    assert torch.isfinite(torch.tensor(loss))
    with torch.no_grad():
        controls = policy(pixels[:1], pixels[-1:])
    assert controls.shape == (1, 4, 2)
    assert controls.isfinite().all() and controls.abs().max() <= 1


def test_push_t_restores_the_matching_goal_after_generating_other_cases():
    pytest.importorskip("mujoco")
    from experiments.manipulation.tasks import PUSH_T, demonstrate, environment, hit, reset

    with environment(PUSH_T) as env:
        frames, actions, start = demonstrate(env, 21)
        assert demonstrate(env, 22) is not None
        torch.testing.assert_close(reset(env, 21, start), frames[0])
        for action in actions:
            env.step(action[None])
        assert hit(env)


def test_manipulation_candidate_pool_uses_current_and_goal_images():
    from experiments.manipulation.run import Windows

    frames = torch.zeros(5, 3, 16, 16, dtype=torch.uint8)
    right = frames.clone()
    right[-1] = 255
    controls = torch.ones(4, 2)
    data = Windows([(frames, -controls), (right, controls)])
    torch.testing.assert_close(data.candidates(frames[:1], right[-1:])[0], controls)
    torch.testing.assert_close(data.candidates(frames[:1], frames[-1:])[0], -controls)


def test_manipulation_stops_on_first_hit_even_inside_a_chunk():
    from types import SimpleNamespace

    from experiments.manipulation.run import rollout
    from experiments.manipulation.tasks import REACH

    class Reacher:
        action_dim = 2
        spec = SimpleNamespace(id=REACH)

        def reset(self, state, seed):
            self.step_count = 0
            return torch.zeros(1, 3, 8, 8)

        def step(self, action):
            self.step_count += 1
            self.transition = SimpleNamespace(
                reward=torch.tensor(float(self.step_count == 2)), done=torch.tensor(False)
            )
            return torch.zeros(1, 3, 8, 8)

    def plan(obs, goal):
        assert obs.eq(0).all() and goal.eq(255).all()
        return torch.zeros(1, 4, 2)

    frames = torch.zeros(5, 3, 8, 8, dtype=torch.uint8)
    frames[-1] = 255
    row = rollout(Reacher(), 1, (frames, None, None), plan, "cpu")
    assert row["success"] == 1 and row["steps"] == 2 and row["reward"] == 1


def test_manipulation_episode_export_keeps_each_policy_on_the_same_row(tmp_path):
    import csv

    from experiments.manipulation.run import POLICIES, save

    rows = [
        {
            "task": "PushT-v0",
            "seed": 10000,
            "goal_id": "",
            "start": "s",
            "goal": "g",
            "reference_steps": 25,
            "policy": policy,
            "success": i % 2,
            "steps": 40 + i,
            "reward": -i,
        }
        for i, policy in enumerate(POLICIES)
    ]
    path = tmp_path / "pilot.csv"
    save(rows, path)
    with path.open() as file:
        (record,) = csv.DictReader(file)
    assert record["seed"] == "10000" and record["start"] == "s" and record["goal"] == "g"
    for row in rows:
        for key in ("success", "steps", "reward"):
            assert record[f"{row['policy']}_{key}"] == str(row[key])


def test_push_t_recreates_exact_simulator_start():
    pytest.importorskip("mujoco")
    from experiments.manipulation.tasks import PUSH_T, demonstrate, environment, reset

    with environment(PUSH_T) as env:
        seed = 10024
        env.world.reset(generator=torch.Generator().manual_seed(seed))
        expected = env.world.data[0].qpos.copy()
        _, _, start = demonstrate(env, seed)
        reset(env, seed, start)
        assert (expected == env.world.data[0].qpos).all()


def test_visual_cube_restores_controls_and_image_across_tasks():
    pytest.importorskip("ogbench")
    from experiments.manipulation.tasks import CUBE, demonstrate, environment, reset

    with environment(CUBE) as env:
        images, actions, start = demonstrate(env, 10000)
        cube = env.envs[0].unwrapped
        reset(env, 10000, start)
        controls = cube.data.ctrl.copy()
        reset(env, 10001)
        torch.testing.assert_close(reset(env, 10000, start), images[0])
        assert (cube.data.ctrl == controls).all()
        env.max_episode_steps = len(actions)
        for action in actions:
            env.step(action[None])
        assert env.transition.success.item()
        assert env.transition.terminated.item() and not env.transition.truncated.item()


def test_push_t_pairs_tolerate_only_one_rgb_level_at_the_same_pose(monkeypatch):
    pytest.importorskip("mujoco")
    from experiments.manipulation.tasks import PUSH_T, demonstrate, environment, reset

    with environment(PUSH_T) as env:
        images, _, start = demonstrate(env, 21)
        original = env.reset
        difference = 1

        def render(**kwargs):
            pixels = original(**kwargs).clone()
            channel = pixels[0, 0, 0, 0]
            channel.add_((difference if channel < 0.5 else -difference) / 255)
            return pixels

        monkeypatch.setattr(env, "reset", render)
        assert torch.equal(reset(env, 21, start), images[0])
        with pytest.raises(ValueError):
            reset(env, 22, start)
        difference = 2
        with pytest.raises(ValueError):
            reset(env, 21, start)


@pytest.mark.parametrize("filename", ["episodes.csv", "control.csv"])
def test_manipulation_pilot_records_all_paired_episodes(filename):
    import csv
    import math
    from collections import Counter
    from pathlib import Path

    from experiments.manipulation.run import POLICIES
    from experiments.manipulation.tasks import CUBE, REACH, TASKS, task_id

    path = Path(__file__).parents[1] / "experiments/manipulation" / filename
    with path.open() as file:
        rows = list(csv.DictReader(file))
    assert Counter(row["task"] for row in rows) == dict.fromkeys(TASKS, 100)
    for task, limit in TASKS.items():
        cases = [row for row in rows if row["task"] == task]
        assert {int(row["seed"]) % 100 for row in cases} == set(range(100))
        assert len({(row["start"], row["goal"]) for row in cases}) == 100
        for row in cases:
            seed = int(row["seed"])
            assert 10000 <= seed < 20000
            assert row["goal_id"] == (str(task_id(seed)) if task == CUBE else "")
            assert 1 <= int(row["reference_steps"]) <= limit
            for policy in POLICIES:
                success = int(row[f"{policy}_success"])
                steps = int(row[f"{policy}_steps"])
                reward = float(row[f"{policy}_reward"])
                assert success in (0, 1) and math.isfinite(reward)
                assert 1 <= steps <= limit and (success or steps == limit)
                if task == REACH:
                    assert reward == success


def test_control_windows_align_rewards_and_terminate_only_at_episode_end():
    from experiments.manipulation.run import Windows

    frames = torch.zeros(6, 3, 4, 4, dtype=torch.uint8)
    actions = torch.zeros(5, 2)
    data = Windows([(frames, actions), (frames[:5], actions[:4])], rewards=[torch.arange(5), torch.arange(5, 9)])
    rewards, terminated = data.outcomes(torch.arange(3))
    assert rewards.tolist() == [[0, 1, 2, 3], [1, 2, 3, 4], [5, 6, 7, 8]]
    assert terminated.tolist() == [[False] * 4, [False] * 3 + [True], [False] * 3 + [True]]
    with pytest.raises(ValueError):
        Windows([(frames, actions)], rewards=[torch.zeros(4)])


@pytest.mark.parametrize("name", ["lewam", "robojepa", "dreamerv3"])
def test_control_trains_and_restarts_from_same_goal_without_retrieval(name, monkeypatch):
    from experiments.manipulation.run import Windows, train
    from torch_world.planning import CEM

    rng = torch.Generator().manual_seed(0)
    pixels = torch.randint(256, (9, 3, 64, 64), generator=rng, dtype=torch.uint8)
    actions = torch.rand(8, 2, generator=rng) * 2 - 1
    data = Windows([(pixels, actions)], rewards=[torch.arange(8).float()])
    monkeypatch.setattr(data, "candidates", lambda *args: pytest.fail("Unexpected retrieval"))
    calls = []
    original = CEM.__call__

    def record(self, model, z, goal, **kwargs):
        calls.append((z.size(1), kwargs["past_actions"]))
        return original(self, model, z, goal, **kwargs)

    monkeypatch.setattr(CEM, "__call__", record)
    controller, loss = train(name, data, 1, Backbone(), control=True)
    assert torch.isfinite(torch.tensor(loss))
    with torch.no_grad():
        policy = controller.episode(pixels[-1:], 42)
        first = policy(pixels[:1])
        second = policy(pixels[1:2])
        again = controller.episode(pixels[-1:], 42)(pixels[:1])
    torch.testing.assert_close(first, again)
    assert first.shape == second.shape == (1, 4 if name == "lewam" else 1, 2)
    assert first.abs().max() <= 1 and second.abs().max() <= 1
    if name == "robojepa":
        assert [length for length, _ in calls] == [1, 2, 1]
        torch.testing.assert_close(calls[1][1], first)
    if name == "dreamerv3":
        assert all(
            next(head.parameters()).grad is not None for head in (controller.model.actor, controller.model.critic)
        )
        assert controller.model.slow_critic[-1].weight.count_nonzero()


def test_push_t_control_uses_same_demonstration_and_native_rewards():
    pytest.importorskip("mujoco")
    from experiments.manipulation.tasks import PUSH_T, demonstrate, environment, reset

    with environment(PUSH_T) as env:
        frames, actions, start = demonstrate(env, 10008)
        train_frames, controls, rewards = demonstrate(env, 10008, training=True)
        assert torch.equal(train_frames, frames) and torch.equal(controls, actions)
        reset(env, 10008, start)
        observed = []
        for action in actions:
            env.step(action[None])
            observed.append(env.transition.reward.item())
        torch.testing.assert_close(rewards, torch.tensor(observed))
