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
        demo["obs/eye_in_hand_rgb"] = frames + 20
        demo["obs/joint_states"] = np.arange(4)[:, None].repeat(7, axis=1)
        demo["obs/gripper_states"] = np.ones((4, 2))
        demo["actions"] = np.arange(4)[:, None].repeat(7, axis=1)
        demo["rewards"] = [9, 0, 0, 1]
        demo["dones"] = [0, 0, 0, 1]

    data = load_libero(path, 2, size=2)
    assert data["observations"].shape == (1, 4, 3, 2, 2)
    assert data["observations"][0, :, 0, :, 0].tolist() == [[0, 10], [1, 11], [2, 12], [3, 13]]
    views = load_libero(path, 2, size=2, wrist=True)["observations"]
    torch.testing.assert_close(views[:, :, :3], data["observations"])
    torch.testing.assert_close(views[:, :, 3:], data["observations"] + 20)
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
    demo = {"observations": pixels, "actions": torch.zeros(1, 12, 7), "states": torch.zeros(1, 13, 9)}
    _, _, original = train("robojepa", [demo], 1, Encoder())
    pixels[0, -1, 0] = 255
    _, _, changed = train("robojepa", [demo], 1, Encoder())
    assert changed[0] != pytest.approx(original[0])


@pytest.mark.parametrize("channels", [3, 6])
def test_libero_evaluate_default_render_size(channels):
    pytest.importorskip("libero")
    from experiments.libero.run import evaluate, train
    from torch_world.envs import make

    demo = {
        "observations": torch.zeros(1, 5, channels, 64, 64, dtype=torch.uint8),
        "states": torch.zeros(1, 5, 9),
        "actions": torch.zeros(1, 4, 7),
    }
    model, targets, _ = train("lewam", [demo], 1)
    with make("LIBERO/goal/0", max_episode_steps=1) as env:
        scores = evaluate(env, model, targets, [1000])
        assert scores["lengths"].tolist() == [1]


@pytest.fixture
def policy_env():
    from types import SimpleNamespace

    robot = SimpleNamespace(_ref_joint_pos_indexes=list(range(7)), _ref_gripper_joint_pos_indexes=[7, 8])
    lane = SimpleNamespace(robots=[robot], sim=SimpleNamespace(data=SimpleNamespace(qpos=np.zeros(9))))
    return SimpleNamespace(batch_size=1, envs=[lane], render_frame=lambda: torch.zeros(1, 3, 64, 64))


@pytest.mark.parametrize("name", ["lewam", "robojepa", "dreamerv3", "bc"])
def test_libero_model_update_and_policy_reset(name, policy_env):
    from experiments.libero.run import Policy, train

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
    policy = Policy(model, targets, policy_env)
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
    models = ("lewam", "robojepa", "dreamerv3", "bc", "nearest")
    policies = [*models, "three_frame_robojepa", "unbounded_dreamerv3"]
    for prefix in ("baseline", "previous"):
        policies.extend(f"{prefix}_{name}" for name in ("lewam", "robojepa", "dreamerv3"))
    policies.extend(f"unsettled_{name}" for name in models if name != "nearest")
    for task, summary in tasks.items():
        demos = summary["demos"].split()
        assert len(demos) == len(set(demos)) == 16 and "8" not in demos
        starts = [row for row in episodes if row["task"] == task]
        assert len(starts) == len({row["start"] for row in starts}) == 3
        assert len({row["settled"] for row in starts}) == 3
        assert {row["seed"] for row in starts} == set(summary["seeds"].split())
        for name in models:
            assert sum(int(row[name]) for row in starts) == int(summary[name])
        for row in starts:
            assert row["cap"] == summary["cap"]
            assert len(row["settled"]) == 16 and row["settled"] != row["start"]
            for policy in policies:
                assert row[policy] in {"0", "1"}
                steps = int(row[f"{policy}_steps"])
                assert 0 < steps <= int(row["cap"])
                assert row[policy] == "1" or steps == int(row["cap"])


def test_libero_demo_candidates_stay_in_episode():
    from experiments.libero.run import DemoPlanner

    states = torch.arange(26).float().view(26, 1)
    actions = torch.cat([torch.full((12, 7), value) for value in (-1.0, 1.0)])
    planner = DemoPlanner(states, actions, [13, 13])
    assert planner.controls.shape == (18, 4, 28)
    assert (planner.controls[:9] == -1).all() and (planner.controls[9:] == 1).all()
    assert planner.history[9, :, 0].tolist() == [13, 13, 13]
    assert planner.history[-1, :, 0].tolist() == [13, 17, 21]


def test_libero_dreamer_observations_and_lighting():
    from experiments.libero.run import augment, dreamer_input

    pixels = torch.full((8, 4, 3, 64, 64), 0.5)
    states = torch.randn(8, 4, 9)
    changed = augment(pixels)
    assert torch.equal(changed[:, 0], changed[:, -1])
    assert not torch.equal(changed, pixels)
    obs = dreamer_input(pixels, states)
    assert torch.equal(obs[..., -9:], states)
    assert torch.equal(obs[:, 0], dreamer_input(pixels[:, 0], states[:, 0]))


def test_libero_planner_ranks_recorded_controls_with_current_state():
    from experiments.libero.run import DemoPlanner

    class Model:
        def rollout(self, z, actions, states):
            assert (states[:, 0] == 0.5).all()
            return actions

        def cost(self, rollout, goal):
            return (rollout[:, 0] - goal).abs().mean(-1)

    planner = DemoPlanner(torch.zeros(10, 9), torch.cat([torch.ones(4, 7), -torch.ones(4, 7)]), [5, 5])
    for value in (-1.0, 1.0):
        goal = torch.full((1, 28), value)
        plan = planner(Model(), torch.zeros(1, 1, 1), goal, torch.full((1, 3, 9), 0.5))
        assert torch.equal(plan[:, 0], goal)
    assert not planner.states.any()


def test_libero_dreamer_replans_with_training_context(policy_env):
    from experiments.libero.run import Policy, build_model

    model = build_model("dreamerv3", None, None).eval()
    policy = Policy(model, (torch.zeros(9), torch.ones(9), None), policy_env)
    actions = []
    with torch.no_grad():
        for i in range(4):
            policy_env.envs[0].sim.data.qpos.fill(i)
            actions.append(torch.cat([policy(None) for _ in range(4)], dim=1))
        obs = torch.zeros(1, 3, 3 * 64 * 64 + 9)
        obs[..., :-9] = -0.5 / 8
        obs[..., -9:] = torch.arange(1, 4)[:, None]
        posterior = model.encode(obs, torch.stack(actions[1:3], 1))
        torch.testing.assert_close(actions[-1], model.act(posterior[:, -1]))


def test_libero_planner_tracks_joint_changes_from_live_pose():
    from experiments.libero.run import DemoPlanner

    class Model:
        def rollout(self, z, actions, states):
            torch.testing.assert_close(states[:, 0], torch.full_like(states[:, 0], 3))
            torch.testing.assert_close(states[:, 1], torch.full_like(states[:, 1], 7))
            return actions

        def cost(self, rollout, goal):
            return torch.zeros(len(rollout))

    planner = DemoPlanner(torch.arange(17.0)[:, None], torch.zeros(16, 7), [17])
    planner(Model(), torch.zeros(1, 1, 1), None, torch.full((1, 3, 1), 3.0))


def test_libero_retrieval_control_uses_nearest_history():
    from experiments.libero.run import DemoPlanner

    q = torch.cat([torch.zeros(5, 9), torch.ones(5, 9)])
    actions = torch.cat([-torch.ones(4, 7), torch.ones(4, 7)])
    planner = DemoPlanner(q, actions, [5, 5])
    assert (planner.nearest(torch.ones(1, 3, 9)) == 1).all()
    assert (planner.nearest(torch.zeros(1, 3, 9)) == -1).all()


def test_libero_lewam_masks_only_missing_history(policy_env, monkeypatch):
    from experiments.libero.run import Policy, build_model

    model = build_model("lewam", torch.randn(5, 7), None)
    masks = []

    def capture(history, goal, history_pad):
        masks.append(history_pad.tolist()[0])
        return torch.zeros(1, 4, 7)

    monkeypatch.setattr(model, "sample_actions", capture)
    policy = Policy(model, (torch.zeros(9), torch.ones(9), None), policy_env)
    for _ in range(9):
        policy(None)
    assert masks == [[True, True, False], [True, False, False], [False, False, False]]
    policy.reset()
    policy(None)
    assert masks[-1] == [True, True, False]


def test_lewam_partial_window_stays_in_demo():
    from experiments.libero.run import lewam_window

    frames, actions, valid = lewam_window(torch.tensor([3, 7]), torch.tensor([0, 1]), torch.tensor([4, 9]))
    assert frames.tolist() == [[4, 4, 4, 4], [8, 9, 9, 9]]
    assert actions.tolist() == [[3, 3, 3, 3], [6, 7, 7, 7]]
    assert valid.tolist() == [[True, False, False, False], [True, True, False, False]]


def test_lewam_selects_goal_using_initial_view():
    from experiments.libero.run import SceneGoals

    views = torch.zeros(2, 3, 64, 64)
    views[1, :, :32] = 1
    goals = SceneGoals(views, torch.tensor([[1.0], [2.0]]))
    assert goals(views[1:]).item() == 2
    assert goals(views[:1]).item() == 2
    goals.reset()
    assert goals(views[:1]).item() == 1


def test_libero_model_upgrades():
    from experiments.libero.run import build_model

    model = build_model("dreamerv3", None, None)
    assert model.horizon == 15 and model.replay_coef == 0.3
    assert any(isinstance(m, nn.Conv2d) for m in model.encoder.modules())
    robo = build_model("robojepa", None, Encoder())
    assert robo.encode(torch.rand(1, 1, 3, 112, 112)).shape[-3:-1] == (4, 4)


def test_libero_checkpoints_preserve_training_rng():
    from experiments.libero.run import train, train_checkpoints

    demo = {"actions": torch.randn(1, 12, 7), "states": torch.randn(1, 13, 9), "observations": torch.zeros(1, 13)}
    expected, _, direct = train("bc", [demo], 3)
    checkpoints = train_checkpoints("bc", [demo], [1, 3])
    first, _, losses = next(checkpoints)
    assert not first.training and len(losses) == 1
    torch.manual_seed(42)
    last, _, actual = next(checkpoints)
    assert actual == direct
    torch.testing.assert_close(last.state_dict(), expected.state_dict())


def test_libero_demo_refinement_bounds_arm_and_preserves_gripper():
    from experiments.libero.run import DemoPlanner

    class Model:
        def rollout(self, z, actions, states):
            return actions

        def cost(self, rollout, goal):
            return rollout[:, 0, 0]

    def refine(model, z, goal, initial_mean, states):
        assert (initial_mean == -0.5).all()
        assert (states[:, 0] == 0.5).all()
        return torch.ones_like(initial_mean)

    controls = torch.cat([torch.ones(4, 7), torch.full((4, 7), -0.5)])
    planner = DemoPlanner(torch.zeros(10, 9), controls, [5, 5], refine)
    result = planner(Model(), torch.zeros(1, 1, 1), None, torch.full((1, 3, 9), 0.5)).reshape(16, 7)
    torch.testing.assert_close(result[:, :6], torch.full((16, 6), -0.42))
    assert (result[:, -1] == -0.5).all()


def test_libero_online_seeds_exclude_held_out_indices():
    from experiments.libero.run import online_seeds

    def indices(seeds):
        return {np.random.default_rng(seed).integers(6) for seed in seeds}

    evaluation = [1000, 1001, 1002]
    training = online_seeds(6, evaluation)
    assert len(training) == len(indices(training)) == 3
    assert indices(training).isdisjoint(indices(evaluation))
    with pytest.raises(ValueError, match="starts"):
        online_seeds(3, evaluation)


@pytest.mark.parametrize("success", [False, True])
def test_libero_online_chunks_stop_and_bootstrap_timeouts(policy_env, success):
    from experiments.libero.run import Policy, build_model, online_episode
    from torch_world.envs.benchmark import Transition

    executed = []

    def step(action):
        executed.append(action)
        policy_env.envs[0].sim.data.qpos.fill(len(executed))
        final = len(executed) == 6
        policy_env.transition = Transition(
            torch.tensor([float(success and final)]),
            torch.tensor([success and final]),
            torch.tensor([not success and final]),
        )

    policy_env.reset = lambda seed: None
    policy_env.step = step
    model = build_model("dreamerv3", None, None).eval()
    policy = Policy(model, (torch.zeros(9), torch.ones(9), None), policy_env)
    obs, actions, rewards, terminated = online_episode(policy, 42)
    assert len(executed) == 6
    assert obs[:, -1].tolist() == [0, 4, 6]
    assert rewards.tolist() == [0, float(success)]
    assert terminated.tolist() == [False, success]
    torch.testing.assert_close(actions.reshape(-1, 7)[:6], torch.cat(executed))
    assert not actions[-1, 14:].any()


def test_libero_online_updates_use_separate_training_episodes(monkeypatch):
    pytest.importorskip("libero")
    from experiments.libero import run
    from experiments.libero.run import build_model, evaluate, finetune_online
    from torch_world.envs import make

    model = build_model("dreamerv3", None, None).eval()
    targets = (torch.zeros(9), torch.ones(9), None)
    before = model.actor[-1].weight.detach().clone()
    seeds = [1000, 1001, 1002]
    batches = []
    loss = run.dreamer_loss

    def capture(model, obs, controls, rewards, done, experts):
        assert experts == 16 and len(controls) == 32
        assert controls[:experts].eq(1).all()
        assert not controls[experts:].eq(1).all()
        batches.append(len(controls))
        return loss(model, obs, controls, rewards, done, experts)

    monkeypatch.setattr(run, "dreamer_loss", capture)
    with make("LIBERO/goal/0", render_size=64, max_episode_steps=5) as env:
        demo = {
            "observations": torch.zeros(1, 13, 3, 64, 64, dtype=torch.uint8),
            "states": torch.zeros(1, 13, 9),
            "actions": torch.ones(1, 12, 7),
            "rewards": torch.arange(12)[None].eq(11).float(),
            "terminated": torch.arange(12)[None].eq(11),
        }
        finetune_online(env, model, targets, seeds, 1, [demo])
        assert len(batches) == 3
        assert not model.training
        assert not torch.equal(model.actor[-1].weight, before)
        scores = evaluate(env, model, targets, seeds)
        assert scores["lengths"].tolist() == [5, 5, 5]


def test_libero_pilot_matches_paired_starts():
    import csv
    from pathlib import Path

    folder = Path(__file__).resolve().parents[1] / "experiments" / "libero"
    with (folder / "episodes.csv").open() as file:
        starts = {
            (row["task"], row["seed"]): row for row in csv.DictReader(file) if int(row["task"].split("/")[-1]) < 2
        }
    with (folder / "pilot.csv").open() as file:
        pilot = list(csv.DictReader(file))
    assert len(pilot) == len(starts) == 30
    policies = [f"{name}_{steps}" for name in ("lewam", "robojepa", "dreamerv3") for steps in (400, 2000, 10000)]
    policies.extend(
        f"interrupted_{name}_{steps}" for name in ("lewam", "robojepa", "dreamerv3") for steps in (400, 2000)
    )
    for row in pilot:
        reference = starts.pop((row["task"], row["seed"]))
        for key in ("start", "settled", "index", "cap"):
            assert row[key] == reference[key]
        for policy in [*policies, "dreamerv3_online"]:
            assert row[policy] in {"0", "1"}
            steps = int(row[f"{policy}_steps"])
            assert 0 < steps <= int(row["cap"])
            assert row[policy] == "1" or steps == int(row["cap"])


def test_libero_wrist_view_and_goal_match(policy_env):
    from experiments.libero.run import Policy, SceneGoals, train

    starts = torch.zeros(2, 6, 64, 64)
    poses = torch.stack([torch.zeros(9), torch.ones(9)])
    goals = SceneGoals(starts, torch.tensor([[1.0], [2.0]]), poses)
    assert goals(starts[:1], poses[1:]).item() == 2
    assert goals(starts[:1], poses[:1]).item() == 2
    demo = {
        "observations": torch.zeros(1, 6, 6, 64, 64, dtype=torch.uint8),
        "states": torch.randn(1, 6, 9),
        "actions": torch.randn(1, 5, 7),
    }
    model, targets, _ = train("lewam", [demo], 1)
    policy_env.render_frame = lambda camera="agentview": torch.full(
        (1, 3, 128, 128), 255 if camera == "robot0_eye_in_hand" else 0, dtype=torch.uint8
    )
    policy = Policy(model, targets, policy_env)
    x, _ = policy.inputs()
    assert x.shape == (1, 6, 64, 64)
    assert not x[:, :3].any() and x[:, 3:].eq(1).all()
    assert policy(None).shape == (1, 7)


def test_libero_robojepa_predicts_action_dependent_joint_rollouts(monkeypatch):
    from experiments.libero.run import build_model

    model = build_model("robojepa", None, Encoder())
    frames = torch.randn(2, 4, 1, 4, 4, 384)
    actions = torch.zeros(2, 3, 28)
    actions[1, 0] = 1
    states = torch.randn(2, 4, 9)
    out = model(frames, actions, states)
    out["loss"].backward()
    assert out["joint_loss"].item() > 0
    assert model.joint_delta[-1].weight.grad.abs().sum() > 0
    observed = []

    def predict(z, actions, states, embodiment):
        observed.append(states)
        return z

    monkeypatch.setattr(model, "predict", predict)
    start = torch.zeros(2, 1, 9)
    model.rollout(frames[:, :1], actions, states=start)
    joint_path = observed[-1]
    torch.testing.assert_close(joint_path[:, :1], start)
    assert not torch.equal(joint_path[0, 1], joint_path[1, 1])
    for i in range(2):
        delta = model.joint_delta(torch.cat([joint_path[:, i], actions[:, i]], -1))
        torch.testing.assert_close(joint_path[:, i + 1], joint_path[:, i] + delta)


def test_libero_dreamer_imitation_only_targets_demonstrations():
    from experiments.libero.run import build_model, dreamer_loss

    model = build_model("dreamerv3", None, None)
    obs = torch.randn(4, 4, 3 * 64 * 64 + 9)
    actions = torch.zeros(4, 3, 28)
    rewards = torch.zeros(4, 3)
    done = torch.zeros_like(rewards, dtype=torch.bool)
    model.forward = lambda *args: {"loss": torch.tensor(0.0), "reward_loss": torch.tensor(0.0)}
    model.act = lambda z: torch.zeros(*z.shape[:2], 28)
    actions[2:] = 1
    assert dreamer_loss(model, obs, actions, rewards, done, 2).item() == 0
    actions[:2] = 1
    assert dreamer_loss(model, obs, actions, rewards, done, 2).item() == pytest.approx(30)


def test_libero_training_seed_controls_initialization_and_sampling():
    from experiments.libero.run import train

    demo = {"actions": torch.randn(1, 12, 7), "states": torch.randn(1, 13, 9), "observations": torch.zeros(1, 13)}
    losses = [train("bc", [demo], 2, seed=s)[2] for s in (0, 1, 0)]
    assert losses[0] == losses[2] and losses[0] != losses[1]


def test_libero_demo_replay_stays_aligned_with_short_online_windows():
    from experiments.libero.run import demo_replay

    demos = [
        {
            "observations": torch.zeros(1, 13, 3, 64, 64, dtype=torch.uint8),
            "states": torch.full((1, 13, 9), value),
            "actions": torch.full((1, 12, 7), value),
            "rewards": torch.arange(12)[None].eq(11).float(),
            "terminated": torch.arange(12)[None].eq(11),
        }
        for value in (-1.0, 1.0)
    ]
    sample = demo_replay(demos, torch.zeros(9), torch.ones(9))
    for length in (1, 2, 3):
        obs, controls, rewards, done = sample(length, 16)
        torch.testing.assert_close(obs[:, :-1, -1], controls[:, :, 0])
        assert done[:8, -1].all() and not done[:, :-1].any()
        torch.testing.assert_close(rewards, done.float())


def test_libero_cem_scores_executable_actions():
    from experiments.libero.run import refine_arm

    class Model:
        def rollout(self, z, actions, states):
            assert (actions[..., 6::7] == 0).all()
            assert actions.abs().max() <= 0.08
            return actions

        def cost(self, rollout, goal):
            return rollout.square().sum((1, 2))

    refine_arm(Model(), torch.zeros(1, 1, 2), torch.zeros(1, 2), torch.zeros(1, 4, 28), torch.zeros(1, 1, 9))


def test_libero_wrist_camera_keeps_default_view():
    pytest.importorskip("libero")
    from torch_world.envs import make

    with make("LIBERO/goal/0", render_size=64) as env:
        view = env.render_frame()
        wrist = env.render_frame(camera="robot0_eye_in_hand")
        assert wrist.shape == view.shape and not torch.equal(wrist, view)
        assert torch.equal(env.render_frame(), view)


def test_libero_multiseed_records_match_pilot():
    import csv
    from pathlib import Path

    folder = Path(__file__).resolve().parents[1] / "experiments" / "libero"
    with (folder / "results.csv").open() as file:
        original = {row["task"]: row["demos"].split() for row in csv.DictReader(file)}
    with (folder / "pilot.csv").open() as file:
        starts = {(row["task"], row["seed"]): row for row in csv.DictReader(file)}
    with (folder / "multiseed.csv").open() as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == len(starts) == 30
    selections = {}
    policies = ["nearest"]
    for name in ("lewam", "robojepa", "dreamerv3", "dreamerv3_online"):
        policies.extend(f"{name}_{seed}" for seed in range(3))
    for row in rows:
        task = row["task"]
        reference = starts.pop((task, row["seed"]))
        assert all(row[key] == reference[key] for key in ("index", "start", "settled", "cap"))
        demos = row["demos"].split()
        assert demos == selections.setdefault(task, demos)
        assert len(demos) == len(set(demos)) == 32 and "8" not in demos
        assert demos[:16] == original[task]
        for name in policies:
            assert row[name] in {"0", "1"}
            steps = int(row[f"{name}_steps"])
            assert 0 < steps <= int(row["cap"])
            assert row[name] == "1" or steps == int(row["cap"])


def test_libero_first_success_matches_post_action_frame(tmp_path):
    h5py = pytest.importorskip("h5py")
    from torch_world.datasets import load_libero

    path = tmp_path / "demo.hdf5"
    with h5py.File(path, "w") as file:
        demo = file.create_group("data/demo_0")
        demo["states"] = np.arange(6)[:, None]
        demo["obs/agentview_rgb"] = np.zeros((6, 2, 2, 3), dtype=np.uint8)
        demo["obs/joint_states"] = np.arange(1, 7)[:, None]
        demo["obs/gripper_states"] = np.zeros((6, 2))
        demo["actions"] = np.arange(6)[:, None]
        demo["rewards"] = demo["dones"] = [0, 0, 0, 0, 0, 1]

    data = load_libero(path, 0, size=2, success=lambda state: state[0] in (3, 5))
    assert data["observations"].shape[1] == 3
    assert data["states"][0, :, 0].tolist() == [1, 2, 3]
    assert data["actions"][0, :, 0].tolist() == [1, 2]
    assert data["rewards"].tolist() == [[0, 1]]
    assert data["terminated"].tolist() == [[False, True]]
    original = load_libero(path, 0, size=2, success=lambda state: False)
    assert original["rewards"].tolist() == [[0, 0, 0, 0, 1]]


def test_libero_gripper_timing_can_change_without_moving_arm():
    from experiments.libero.run import DemoPlanner

    class Model:
        def rollout(self, z, actions, states):
            return actions

        def cost(self, rollout, goal):
            return (rollout[:, 0, 6::7] - goal).square().sum(1)

    controls = torch.zeros(4, 7)
    controls[:, 6] = 1
    controls[:3, 6] = -1

    def refine(model, z, goal, initial_mean, states):
        return initial_mean

    planner = DemoPlanner(torch.arange(5.0)[:, None], controls, [5], refine)
    goal = torch.tensor([-1.0, -1.0, 1.0, 1.0])
    args = Model(), torch.zeros(1, 1, 1), goal, torch.zeros(1, 3, 1)
    torch.testing.assert_close(planner(*args)[0, 0, 6::7], controls[:, 6])
    planner.gripper_search = True
    plan = planner(*args)
    torch.testing.assert_close(plan[0, 0, 6::7], goal)
    assert not plan.reshape(16, 7)[:, :6].any()


def test_libero_goal_match_prioritizes_scene_over_wrist_motion():
    from experiments.libero.run import SceneGoals

    starts = torch.zeros(2, 6, 64, 64)
    starts[0, :3, 10:14, 10:14] = 1
    starts[1, :3, 10:14, 20:24] = 1
    starts[1, 3:, :32] = 1
    current = torch.cat([starts[:1, :3], starts[1:, 3:]], 1)
    goals = SceneGoals(starts, torch.arange(2))
    assert goals(current).item() == 0


def test_libero_exposure_matches_each_camera_separately():
    from experiments.libero.run import camera_gain

    live = torch.full((1, 6, 8, 8), 0.4)
    recorded = torch.tensor([0.6, 0.41])
    corrected = live * camera_gain(live, recorded)
    torch.testing.assert_close(corrected[:, :3], torch.full_like(live[:, :3], 0.6))
    torch.testing.assert_close(corrected[:, 3:], live[:, 3:])


def test_libero_timing_comparison_uses_paired_starts():
    import csv
    from pathlib import Path

    folder = Path(__file__).resolve().parents[1] / "experiments" / "libero"
    with (folder / "multiseed.csv").open() as file:
        starts = {(r["task"], r["seed"]): r for r in csv.DictReader(file)}
    with (folder / "timing.csv").open() as file:
        for row in csv.DictReader(file):
            reference = starts.pop((row["task"], row["seed"]))
            assert all(row[key] == reference[key] for key in ("index", "start", "settled", "cap", "demos"))
            for name in ("lewam", "robojepa", "dreamerv3", "dreamerv3_online"):
                variants = ("control", "combined") if name == "dreamerv3_online" else ("control", "policy", "combined")
                for variant in variants:
                    key = f"{name}_{variant}"
                    assert row[key] in {"0", "1"}
                    length = int(row[f"{key}_steps"])
                    assert 0 < length <= int(row["cap"])
                    assert row[key] == "1" or length == int(row["cap"])
    assert not starts
