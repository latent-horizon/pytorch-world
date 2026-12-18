import numpy as np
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


@pytest.mark.parametrize("filename", ["episodes.csv", "control.csv", "corrected.csv"])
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


@pytest.mark.parametrize("seed, early", [(0, True), (10008, False)])
def test_control_push_t_ends_at_first_hit_and_rewards_full_pose(seed, early):
    pytest.importorskip("mujoco")
    from experiments.manipulation.tasks import PUSH_T, demonstrate, environment, reset

    with environment(PUSH_T) as env:
        frames, actions, start = demonstrate(env, seed)
        reset(env, seed, start)
        for step, action in enumerate(actions, start=1):
            env.step(action[None])
            if env.transition.success.item():
                break
        assert env.transition.success.item()
        assert (step < len(actions)) == early
        pixels, controls, rewards = demonstrate(env, seed, training=True, first_hit=True)
        assert torch.equal(pixels, frames[: step + 1]) and torch.equal(controls, actions[:step])
        assert len(rewards) == step and rewards[-1] > 1 and (rewards[:-1] < 1).all()


def test_control_lewam_windows_mask_history_and_tail_within_episode():
    from experiments.manipulation.run import Windows

    def demo(start, length):
        frames = torch.arange(start, start + length + 1)
        return frames[:, None, None, None].expand(-1, 3, 4, 4).byte(), frames[:-1, None].float()

    data = Windows([demo(0, 8), demo(100, 5)])
    with torch.random.fork_rng():
        torch.manual_seed(0)
        batch = data.lewam_batch(torch.tensor([0, 4, 5, 6]))
    assert batch["history_pad"].tolist() == [[True, False], [False, False], [True, False], [True, False]]
    assert batch["action_valid"].sum(1).tolist() == [8, 4, 5, 4]
    assert batch["actions"][2, :5, 0].tolist() == list(range(100, 105))
    assert batch["remaining"].tolist() == pytest.approx([0.2, 0.1, 0.1, 0.1])
    assert batch["actions"][~batch["action_valid"]].eq(0).all()
    torch.testing.assert_close(batch["goal_pixels"][1:], batch["future_pixels"][1:, 0])


def test_control_lewam_detects_collapsed_features():
    from experiments.manipulation.control import check_features

    with pytest.raises(RuntimeError, match="collapse"):
        check_features(torch.ones(32, 64))
    check_features(torch.randn(32, 64))


def test_online_reacher_replay_preserves_time_limits_and_transitions():
    from experiments.manipulation.online import replay_batch

    replay = []
    for first in (0, 100):
        steps = torch.arange(first, first + 66)
        replay.append((steps[:, None].byte(), steps[:-1, None].float(), steps[1:].float(), torch.zeros(65).bool()))
    pixels, actions, rewards, terminated = replay_batch(replay, torch.Generator().manual_seed(0))
    assert pixels.shape == (4, 65, 1)
    torch.testing.assert_close(pixels[:, :-1] * 255, actions)
    torch.testing.assert_close(pixels[:, 1:, 0] * 255, rewards)
    assert not terminated.any()


def test_online_reacher_ignores_goal_and_resets_state():
    from experiments.manipulation.online import OnlineController
    from torch_world.models import DreamerV3

    model = DreamerV3(2, cnn_depth=4, deter_dim=32, hidden_dim=32, stoch=4, classes=4, sample=True)
    policy = OnlineController(model.eval(), 2)
    image = torch.zeros(1, 3, 64, 64, dtype=torch.uint8)
    with torch.no_grad():
        step = policy.episode(image, 12)
        first = step(image)
        step(image)
        again = policy.episode(image + 255, 12)(image)
    torch.testing.assert_close(first, again)


def test_released_push_t_uses_recorded_goal_and_stops_inside_plan():
    from experiments.manipulation.released import evaluate_case

    class Simulator:
        def reset(self, *, seed, options):
            self.count = 0
            assert seed == 8 and options["goal_state"] == 25 and options["state"] == 0

        def render(self):
            return torch.zeros(4, 4, 3, dtype=torch.uint8).numpy()

        def step(self, action):
            self.count += 1
            return {}, -1, self.count == 7, False, {}

    class Policy:
        def episode(self, goal, seed):
            assert seed == 8 and goal.shape == (1, 3, 4, 4) and goal.eq(255).all()
            return lambda obs: torch.zeros(1, 5, 2)

    image = torch.full((4, 4, 3), 255, dtype=torch.uint8).numpy()
    result = evaluate_case(Simulator(), Policy(), 8, 0, 25, image)
    assert result["success"] == 1 and result["steps"] == 7


def test_released_push_t_records_distinct_dataset_windows():
    import csv
    from pathlib import Path

    path = Path(__file__).parents[1] / "experiments/manipulation/released.csv"
    with path.open() as file:
        rows = list(csv.DictReader(file))
    assert [int(row["episode"]) for row in rows] == list(range(100))
    assert len({row["index"] for row in rows}) == 100
    assert len({(row["start"], row["goal"]) for row in rows}) == 100
    for row in rows:
        assert int(row["success"]) in (0, 1)
        assert 1 <= int(row["steps"]) <= 50
        if not int(row["success"]):
            assert int(row["steps"]) == 50


def test_push_t_paper_draw_matches_upstream_eligible_rows():
    from experiments.manipulation.pusht import draw, sample_rows

    lengths = np.array([26, 23, 28, 51, 65])
    offsets = lengths.cumsum() - lengths
    eligible = np.concatenate([np.arange(o, o + length - 25) for o, length in zip(offsets, lengths, strict=True)])
    for seed in [42, 0, 1]:
        expected = np.sort(eligible[np.random.default_rng(seed).choice(len(eligible) - 1, 50, replace=False)])
        rows = np.arange(sum(lengths))
        data = draw({"ep_len": lengths, "ep_offset": offsets.astype(np.uint64), "pixels": rows, "state": -rows}, seed)
        episodes, indices = data["episode"], data["index"]
        np.testing.assert_array_equal(data["start"], expected)
        np.testing.assert_array_equal(data["goal"], expected + 25)
        np.testing.assert_array_equal(data["state"], -expected)
        np.testing.assert_array_equal(data["goal_state"], -expected - 25)
        np.testing.assert_array_equal(indices, expected)
        assert np.all(indices >= offsets[episodes]) and np.all(indices + 25 < offsets[episodes] + lengths[episodes])
        assert len(np.unique(episodes)) < len(indices)
    with pytest.raises(ValueError):
        sample_rows(lengths[:2], offsets[:2], 0)


def test_push_t_batch_uses_recorded_start_and_freezes_each_success():
    from experiments.manipulation.pusht import evaluate

    def image(level):
        return np.full((4, 4, 3), level, dtype=np.uint8)

    class Env:
        def reset(self, seed):
            self.steps = 0

        def _set_state(self, state):
            self.state = state

        def _set_goal_state(self, goal):
            self.goal = goal

        def step(self, action):
            assert self.steps < self.goal
            self.steps += 1
            return None, 0, self.steps == self.goal, False, {}

        def render(self):
            assert self.steps > 0
            return image(self.steps)

    class Model(torch.nn.Module):
        frameskip = 5

        def encode(self, pixels):
            return pixels.mean((-2, -1))

        def sample_actions(self, history, goals, *, history_pad, remaining, generator, clamp):
            if len(goals) == 2:
                assert history_pad[:, 0].all() and not history_pad[:, 1].any()
                assert torch.all(history[0, 1] < history[1, 1])
                torch.testing.assert_close(remaining, torch.tensor([0.5, 0.5]))
                self.last = history[1, 1].clone(), goals[1].clone()
            else:
                assert not history_pad.any()
                torch.testing.assert_close(history[0, 0], self.last[0])
                torch.testing.assert_close(goals[0], self.last[1])
                torch.testing.assert_close(remaining, torch.tensor([0.4]))
            return torch.zeros(len(history), 10, 2)

    batch = {
        "state": [0, 0],
        "goal_state": [1, 7],
        "start": np.stack([image(0), image(10)]),
        "goal": np.stack([image(20), image(40)]),
    }
    policy = Model()
    policy.weight = torch.nn.Parameter(torch.zeros(()))
    steps, hits = evaluate([Env(), Env()], policy, batch, 42, "reactive")
    assert steps.tolist() == [1, 7] and hits.all()


def test_push_t_paper_records_all_paired_draws():
    import csv
    from pathlib import Path

    path = Path(__file__).parents[1] / "experiments/manipulation/pusht.csv"
    with path.open() as file:
        rows = list(csv.DictReader(file))
    assert [int(row["seed"]) for row in rows] == [seed for seed in (42, 0, 1) for _ in range(50)]
    assert len({row["index"] for row in rows}) == 150
    for row in rows:
        assert len(row["start"]) == len(row["goal"]) == 16
        for mode in ("reactive", "best_of_32", "gradient"):
            assert row[f"{mode}_success"] in ("0", "1")
            assert 1 <= int(row[f"{mode}_steps"]) <= 50
            if row[f"{mode}_success"] == "0":
                assert int(row[f"{mode}_steps"]) == 50


def test_online_reacher_evaluation_matches_offline_starts():
    import csv
    from pathlib import Path

    from experiments.manipulation.tasks import REACH, TASKS

    root = Path(__file__).parents[1] / "experiments/manipulation"
    with (root / "corrected.csv").open() as file:
        offline = {row["seed"]: row for row in csv.DictReader(file) if row["task"] == REACH}
    with (root / "online.csv").open() as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 100 and {row["seed"] for row in rows} == set(offline)
    for row in rows:
        match = offline[row["seed"]]
        assert all(row[key] == match[key] for key in ("task", "start", "goal", "reference_steps"))
        success = int(row["dreamerv3_online_success"])
        steps = int(row["dreamerv3_online_steps"])
        assert success in (0, 1) and float(row["dreamerv3_online_reward"]) == success
        assert 1 <= steps <= TASKS[REACH] and (success or steps == TASKS[REACH])


def test_lewam_suite_keeps_paired_endpoints_and_episode_boundaries():
    from experiments.manipulation.lewam_suite import Endpoints, draw

    steps = np.tile(np.arange(130), 4)
    episodes = np.repeat([2, 3, 6, 8], 130)
    state = np.arange(len(steps))
    data = {
        "step_idx": steps,
        "ep_idx": episodes,
        "state": state,
        "pixels": np.zeros((len(steps), 4, 4, 3), dtype=np.uint8),
    }
    batch = draw(data, 100, 42, {"state", "pixels"})
    valid = state[steps < 30]
    rows = np.sort(valid[np.random.default_rng(42).choice(len(valid) - 1, 50, replace=False)])
    np.testing.assert_array_equal(batch["index"], rows)
    np.testing.assert_array_equal(batch["episode"], episodes[rows])
    np.testing.assert_array_equal(batch["step"], steps[rows])
    endpoints = Endpoints(batch, 100)
    with pytest.raises(ValueError, match="goal offset"):
        endpoints.load_chunk(episodes[rows], steps[rows], steps[rows] + 100)
    pairs = endpoints.load_chunk(episodes[rows], steps[rows], steps[rows] + 101)
    for pair, row in zip(pairs, rows, strict=True):
        assert pair["pixels"].shape == (2, 3, 4, 4)
        assert pair["state"].tolist() == [row, row + 100]


def test_lewam_drawer_resume_restores_released_metric(monkeypatch):
    import sys
    from types import SimpleNamespace

    from experiments.manipulation import lewam_suite as suite

    plugin = SimpleNamespace(_EEF1=slice(9, 12))
    monkeypatch.setitem(sys.modules, "lewam.envs.dexmimicgen_env", plugin)
    options = {"goal_offset_steps": 50, "eval_budget": 100, "callables": []}
    monkeypatch.setattr(suite, "settings", lambda *args: ({}, options))
    monkeypatch.setattr(suite, "policy", lambda *args: SimpleNamespace(_step=[1]))

    def evaluate(**kwargs):
        assert plugin._EEF1 == slice(19, 22)
        return {"episode_successes": np.ones(1)}

    world = SimpleNamespace(set_policy=lambda agent: None, evaluate=evaluate, close=lambda: None)
    monkeypatch.setitem(sys.modules, "stable_worldmodel", SimpleNamespace(World=lambda **kwargs: world))
    batch = dict.fromkeys(("index", "step", "episode"), np.zeros(1, dtype=int))
    batch["proprio"] = np.zeros((1, 2, 38))
    done = {("reactive", "torch_world")}
    results = suite.run("drawer", None, None, None, batch, 42, corrected=True, completed=done)
    assert next(results) == ("best_of_32", "torch_world", [1], [1])
    results.close()
    assert plugin._EEF1 == slice(9, 12)


def test_lewam_suite_keeps_both_outcomes_and_full_timeouts():
    import csv
    from pathlib import Path

    root = Path(__file__).parents[1] / "experiments/manipulation"
    budgets = {
        "cube": 50,
        "scene": 50,
        "puzzle": 50,
        "reacher": 50,
        "pointmaze": 100,
        "tworoom": 150,
        "drawer": 100,
        "transport": 100,
        "toolhang": 100,
    }
    with (root / "lewam_suite.csv").open() as file:
        paired = list(csv.DictReader(file))
    with (root / "drawer_corrected.csv").open() as file:
        corrected = list(csv.DictReader(file))
    assert len(paired) == 1350 and len(corrected) == 150
    for task in budgets:
        for seed in (42, 0, 1):
            rows = [r for r in paired if r["task"] == task and int(r["seed"]) == seed]
            indices = [int(r["index"]) for r in rows]
            assert len(indices) == 50 and indices == sorted(set(indices))
    keys = ("task", "seed", "episode", "step", "index", "start", "goal")
    drawer = [r for r in paired if r["task"] == "drawer"]
    for a, b in zip(drawer, corrected, strict=True):
        assert all(a[key] == b[key] for key in keys)
    for rows, prefixes in [(paired, ("", "reference_")), (corrected, ("",))]:
        for row in rows:
            budget = budgets[row["task"]]
            assert len(row["start"]) == len(row["goal"]) == 16
            for prefix in prefixes:
                for mode in ("reactive", "best_of_32", "gradient"):
                    success = int(row[f"{prefix}{mode}_success"])
                    steps = int(row[f"{prefix}{mode}_steps"])
                    assert success in (0, 1) and 1 <= steps <= budget
                    assert success or steps == budget
