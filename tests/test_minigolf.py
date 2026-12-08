import pytest
import torch

from torch_world.envs import list_envs, make
from torch_world.envs.minigolf import DIFFICULTY, HOLES, MiniGolf

GOLF = [s.id for s in list_envs(category="games")]


def test_every_hole_is_registered_with_its_tier():
    assert len(GOLF) == len(HOLES) == len(DIFFICULTY)
    for spec in list_envs(category="games"):
        assert DIFFICULTY[spec.kwargs["hole"]] in spec.tags


@pytest.mark.parametrize("id", GOLF)
def test_reference_player_holes_out_and_the_holed_state_absorbs(id):
    env = make(id, size=16)
    env.reset()
    policy = env.reference_policy()
    while not env.transition.done.all():
        env.step(policy())
    assert env.transition.success.all()
    assert env.distance(env.state).eq(0).all()
    holed = env.state.clone()
    assert torch.equal(env.simulate(holed, torch.tensor([[1.0, 0.0]])), holed)


def test_random_shots_stay_on_the_course_and_match_single_lanes():
    env = MiniGolf("pinball", batch_size=64)
    shots = torch.rand(64, 2, generator=torch.Generator().manual_seed(0)) * 2 - 1
    end = env.simulate(env.state, shots)
    assert not env._blocked(end[:, :2]).any()
    single = torch.cat([env.simulate(env.state[:1], shot[None]) for shot in shots[:8]])
    assert torch.allclose(end[:8], single)


def test_water_returns_the_ball_to_where_it_was_played():
    course = ("#######", "#T.WWW#", "#....H#", "#######")
    env = MiniGolf(course=course)
    end = env.simulate(env.state, torch.tensor([[0.33, 0.0]]))
    assert torch.equal(end, env.state)
    _, path = env.simulate(env.state, torch.tensor([[0.33, 0.0]]), path=True)
    assert env._water[path[:, 0, 1].long(), path[:, 0, 0].long()].any()


def test_fast_balls_lip_out_and_slow_balls_drop():
    env = MiniGolf(course=("################", "#T.....H...WWWW#", "################"), batch_size=2)
    start = torch.tensor([[6.5, 1.5, 0.0], [6.5, 1.5, 0.0]])
    end = env.simulate(start, torch.tensor([[0.6, 0.0], [0.25, 0.0]]))
    assert end.tolist() == [[6.5, 1.5, 0.0], [7.5, 1.5, 1.0]]


def test_short_shots_wait_and_slopes_pull():
    env = MiniGolf("uphill")
    assert torch.equal(env.simulate(env.state, torch.tensor([[0.05, 0.0]])), env.state)
    on_slope = torch.tensor([[7.5, 2.5, 0.0]])
    assert env.simulate(on_slope, torch.tensor([[0.2, 0.0]]))[0, 0] < 7.5


def test_render_draws_the_ball_and_the_course():
    env = MiniGolf("water", batch_size=2, size=32)
    frames = env.reset()
    assert frames.shape == (2, 3, 32, 32) and 0 <= frames.min() <= frames.max() <= 1
    moved = env.render(torch.tensor([[2.5, 1.5, 0.0], [2.5, 3.5, 0.0]]))
    assert not torch.equal(moved[0], moved[1])
    assert env.render_goal_frame().shape[-1] == env.render_size


def test_course_maps_are_validated():
    with pytest.raises(ValueError, match="Unknown hole"):
        MiniGolf("windmill")
    with pytest.raises(ValueError, match="one tee"):
        MiniGolf(course=("####", "#..#", "####"))
    with pytest.raises(ValueError, match="closed"):
        MiniGolf(course=("####", "TH..", "####"))
    with pytest.raises(ValueError, match="water"):
        MiniGolf(course=("#####", "#TWH#", "#####")).reset(torch.tensor([[2.5, 1.5, 0.0]]))
