import copy
import math

import numpy as np
import torch

from torch_world.envs import make
from torch_world.envs.utils import NumpyStreams

REACH = "DMControl/reacher-easy"
PUSH_T = "PushT-v0"
PUSH_T_GOAL_STEP = 25
PUSH = "ManiSkill/PushCube-v1"
PICK = "ManiSkill/PickCube-v1"
CUBE = "OGBench/visual-cube-single-play-v0"
TASKS = {REACH: 100, PUSH_T: 50, PUSH: 50, PICK: 50, CUBE: 100}


def task_id(seed):
    return seed % 5 + 1


def environment(task):
    options = {"size": 64, "render_size": 64, "max_episode_steps": TASKS[task]}
    if task == CUBE:
        return make(task, **options)
    if task == REACH:
        options["action_repeat"] = 1
    elif task == PUSH_T:
        options["options"] = {"target": False}
    else:
        options.update(control_mode="pd_ee_delta_pos", sim_backend="physx_cpu")
    return make(task, observation="rgb", **options)


def frame(pixels):
    return (pixels[0] * 255).round().byte()


def reset(env, seed, start=None):
    if env.spec.id == PUSH_T:
        env.initial = None
        env.goal = start[1] if start is not None else None
    if env.spec.id == CUBE:
        env.task_id = task_id(seed)
    pixels = frame(env.reset(state=None, seed=seed))
    if env.spec.id == PUSH_T and start is not None:
        initial, _, recorded = start
        if not torch.equal(env.state, initial) or (pixels.short() - recorded).abs().max() > 1:
            raise ValueError(f"PushT reset mismatch at seed {seed}")
        return recorded.clone()
    if env.spec.id == CUBE and start is not None:
        import mujoco

        cube = env.envs[0].unwrapped
        data, recorded = start
        if not np.array_equal(cube.data.qpos, data.qpos) or not np.array_equal(cube.data.mocap_pos, data.mocap_pos):
            raise ValueError(f"Cube pose or target mismatch at seed {seed}")
        mujoco.mj_copyData(cube.data, cube.model, data)
        return recorded.clone()
    return pixels


def hit(env):
    transition = env.transition
    if env.spec.id == REACH:
        return transition.reward.item() > 0
    return transition.success.item()


def reach_action(env):
    physics = env.envs[0].physics
    x, y = physics.named.model.geom_pos["target", :2]
    wrist = math.copysign(2 * math.acos(math.hypot(x, y) / 0.24), physics.data.qpos[1])
    target = np.array([math.atan2(y, x) - wrist / 2, wrist])
    error = target - physics.data.qpos
    error[0] = math.remainder(error[0], math.tau)
    return torch.tensor(3 * error - 0.15 * physics.data.qvel, dtype=torch.float32)


def panda_actions(env):
    robot = env.groups[0][0].unwrapped
    cube = (robot.obj if env.spec.id == PUSH else robot.cube).pose.p[0].clone()
    if env.spec.id == PUSH:
        goal = robot.goal_region.pose.p[0]
        waypoints = [(cube + cube.new_tensor([-0.065, 0, dz]), -1) for dz in (0.1, 0.005)]
        waypoints.append((goal + cube.new_tensor([0, 0, 0.025]), -1))
    else:
        goal = robot.goal_site.pose.p[0]
        above = cube + cube.new_tensor([0, 0, 0.1])
        waypoints = [(above, 1), (cube, 1), (cube, -1), (above, -1), (goal, -1)]
    for target, grip in waypoints:
        for step in range(12):
            delta = target - robot.agent.tcp.pose.p[0]
            if step >= 4 and delta.norm() < 0.007:
                break
            yield torch.cat((delta * 10, delta.new_tensor([grip]))).cpu()
    while True:
        yield torch.tensor([0.0, 0.0, 0.0, -1.0])


def expert(env, seed):
    if env.spec.id == REACH:
        while True:
            yield reach_action(env)
    elif env.spec.id == CUBE:
        from ogbench.manipspace.oracles.markov.cube_markov import CubeMarkovOracle

        cube = env.envs[0].unwrapped
        oracle = CubeMarkovOracle(env=cube)
        rng = NumpyStreams(1)
        rng.seed(0, seed)
        rng.call(0, oracle.reset, None, None)
        while True:
            info = cube.compute_ob_info()
            info["privileged/target_block"] = 0
            info["privileged/target_block_pos"] = cube.cur_task_info["goal_xyzs"][0]
            info["privileged/target_block_yaw"] = np.zeros(1)
            yield torch.as_tensor(oracle.select_action(None, info), dtype=torch.float32)
    else:
        yield from panda_actions(env)


def demonstrate(env, seed, *, training=False, first_hit=False):
    if env.spec.id == PUSH_T:
        generator = torch.Generator().manual_seed(seed)
        demo = env.world.collect(PUSH_T_GOAL_STEP + 1, noise=0, generator=generator)
        start, goal = demo["states"][:, 0], demo["states"][:, -1]
        if env.distance(start, goal).item() < 0.02:
            return None
        pixels = frame(demo["pixels"])
        actions = demo["actions"][0, :-1]
        if training:
            states = demo["states"][:, 1:]
            if first_hit:
                success = env.success(states, goal)[0]
                end = success.nonzero()[0, 0].item() + 1
                position = (states[0, :end, :4] - goal[0, :4]).norm(dim=-1) / env.world.radius
                angle = env.world.angle(states[:, :end], goal)[0] / env.world.max_angle
                rewards = success[:end].float() + (1 + position + angle).reciprocal()
                return pixels[: end + 1], actions[:end], rewards
            rewards = -env.distance(states, goal)[0] - 0.001 * actions.square().sum(-1)
            return pixels, actions, rewards
        return pixels, actions, (start, goal, pixels[0])
    pixels = [reset(env, seed)]
    start = (copy.copy(env.envs[0].unwrapped.data), pixels[0]) if env.spec.id == CUBE else None
    if env.spec.id == REACH:
        upstream = env.envs[0]
        if upstream.task.get_reward(upstream.physics):
            return None
    actions, rewards = [], []
    for action in expert(env, seed):
        actions.append(action.clamp(-1, 1))
        pixels.append(frame(env.step(actions[-1][None])))
        if training:
            rewards.append(env.transition.reward.item())
        if hit(env):
            return torch.stack(pixels), torch.stack(actions), torch.tensor(rewards) if training else start
        if env.transition.done.item():
            return None
