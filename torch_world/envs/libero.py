import numpy as np

from torch_world.envs.lanes import MujocoLanes
from torch_world.envs.registry import get_spec
from torch_world.envs.utils import NumpyStreams


class LIBERO(MujocoLanes):
    suite = "LIBERO"

    def __init__(
        self,
        suite,
        task_id,
        *,
        batch_size=1,
        observation="state",
        size=None,
        camera="agentview",
        quality="high",
        render_size=None,
        device=None,
        max_episode_steps=1000,
        settle_steps=5,
    ):
        self.spec = get_spec(f"LIBERO/{suite}/{task_id}")
        if max_episode_steps < 1:
            raise ValueError("max_episode_steps must be positive")
        if not isinstance(settle_steps, int) or settle_steps < 0:
            raise ValueError("settle_steps must be a nonnegative integer")
        try:
            from libero.libero import benchmark
        except ImportError as exc:
            raise ImportError("Install LIBERO with: pip install hf-libero==0.1.6") from exc
        super().__init__(
            batch_size, size, device, observation=observation, camera=camera, quality=quality, render_size=render_size
        )
        from libero.libero.envs.env_wrapper import ControlEnv

        self.settings = {
            "suite": suite,
            "task_id": task_id,
            "batch_size": batch_size,
            "observation": observation,
            "size": size,
            "camera": camera,
            "quality": quality,
            "render_size": render_size,
            "max_episode_steps": max_episode_steps,
            "settle_steps": settle_steps,
        }
        self.max_episode_steps = max_episode_steps
        self.settle_steps = settle_steps
        tasks = benchmark.get_benchmark(f"libero_{suite}")()
        self.instruction = tasks.get_task(task_id).language
        self._initial_states = tasks.get_task_init_states(task_id)
        self._streams = NumpyStreams(batch_size)
        self._scene_option = self.mujoco.MjvOption()
        self._scene_option.geomgroup[:2] = (0, 1)
        self._start_site_rgba = [None] * batch_size

        def make():
            lane = len(self.envs)
            self._streams.seed(lane, lane)
            return self._streams.call(
                lane,
                ControlEnv,
                bddl_file_name=tasks.get_task_bddl_file_path(task_id),
                use_camera_obs=False,
                has_offscreen_renderer=False,
                hard_reset=False,
                ignore_done=True,
            )

        self._build(make)
        self._bounds(*self.envs[0].env.action_spec)
        self.reset(seed=0)

    def _physics(self, lane):
        sim = self.envs[lane].sim
        return sim.model._model, sim.data._data

    def _state(self, lane):
        data = self.envs[lane].sim.data
        return np.concatenate((data.qpos, data.qvel))

    def _reset_lane(self, lane, seed):
        env = self.envs[lane]
        self._streams.seed(lane, seed)
        self._streams.call(lane, env.reset)
        env.robots[0].gripper.current_action.fill(0)
        index = np.random.default_rng(seed).integers(len(self._initial_states))
        env.set_init_state(self._initial_states[index])
        for _ in range(self.settle_steps):
            env.step(np.zeros(self.action_dim))
        self._start_site_rgba[lane] = env.sim.model.site_rgba.copy()
        return self._state(lane)

    def _step_lane(self, lane, action):
        _, reward, success, _ = self.envs[lane].step(action)
        return self._state(lane), reward, success, False, success

    def render_goal_frame(self):
        colors = [env.sim.model.site_rgba for env in self.envs]
        current = [rgba.copy() for rgba in colors]
        try:
            for rgba, start in zip(colors, self._start_site_rgba, strict=True):
                rgba[:] = start
            return super().render_goal_frame()
        finally:
            for rgba, saved in zip(colors, current, strict=True):
                rgba[:] = saved
