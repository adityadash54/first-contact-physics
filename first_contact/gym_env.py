"""The same task behind the standard Gymnasium interface, so any RL library can use it."""
import gymnasium as gym
import numpy as np

from . import TaskRange, VecPressEnv
from .arm import JOINT_KD, JOINT_KP, build_sim


class ForearmPressEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, task_range=None):
        if task_range is None:
            task_range = TaskRange()
            task_range.joint_kp, task_range.joint_kd = JOINT_KP, JOINT_KD
        self._env = VecPressEnv(build_sim(), 1, task_range)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (self._env.OBS,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (1,), np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        obs = self._env.reset([int(self.np_random.integers(2**62))])
        self._t = 0
        return obs[0].astype(np.float32), self._info()

    def step(self, action):
        obs = self._env.step(np.asarray(action, dtype=float).reshape(1))
        self._t += 1
        return obs[0].astype(np.float32), float(self._env.reward[0]), False, self._t >= self._env.HORIZON, self._info()

    def _info(self):
        return dict(force=float(self._env.force[0]), target=float(self._env.target[0]), peak=float(self._env.peak[0]))
