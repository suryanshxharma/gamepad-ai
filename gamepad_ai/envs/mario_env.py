"""
Custom Mario environments with Frame Stacking, Frame Skip, and Speedrun reward shaping.
Supports both Gymnasium and Gym wrappers.
"""

from typing import Tuple, Dict, Any
import numpy as np
import cv2

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:
    import gym
    from gym import spaces

class MarioSpeedrunEnv(gym.Wrapper):
    """
    Optimized Super Mario Bros environment wrapper:
    - Grayscale downsampling to 84x84
    - 4-frame stacking for temporal motion context
    - Forward progress, speed incentive, and death penalty reward shaping
    """
    def __init__(self, env: Any, frame_skip: int = 1):
        super().__init__(env)
        self.frame_skip = frame_skip
        self.frames = []
        self.prev_x = 40
        self.prev_time = 400
        self.idle_steps = 0

        self.observation_space = spaces.Box(
            low=0, high=255, shape=(4, 84, 84), dtype=np.uint8
        )

    def _preprocess(self, obs: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(obs, cv2.COLOR_RGB2GRAY)
        resized = cv2.resize(gray, (84, 84), interpolation=cv2.INTER_AREA)
        return resized

    def reset(self, **kwargs) -> Tuple[np.ndarray, Dict[str, Any]]:
        res = self.env.reset(**kwargs)
        if isinstance(res, tuple):
            obs, info = res[0], res[1]
        else:
            obs, info = res, {}
            
        processed = self._preprocess(obs)
        self.frames = [processed] * 4
        self.prev_x = info.get('x_pos', 40)
        self.prev_time = info.get('time', 400)
        self.idle_steps = 0
        return np.stack(self.frames, axis=0), info

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        total_reward = 0.0
        terminated = False
        truncated = False
        info = {}

        for _ in range(self.frame_skip):
            res = self.env.step(action)
            if len(res) == 5:
                obs, reward, term, trunc, info = res
            else:
                obs, reward, term, info = res
                trunc = False
                
            total_reward += reward
            if term or trunc:
                terminated = term
                truncated = trunc
                break

        processed = self._preprocess(obs)
        self.frames.pop(0)
        self.frames.append(processed)

        current_x = info.get('x_pos', self.prev_x)
        current_time = info.get('time', self.prev_time)
        flag = info.get('flag_get', False)

        # Speedrun reward shaping: aggressive forward speed
        dx = current_x - self.prev_x
        shaped_reward = dx * 2.0 - 0.1  # -0.1 time penalty per frame to incentivize speed!

        if dx <= 0:
            self.idle_steps += 1
            shaped_reward -= 0.5
        else:
            self.idle_steps = 0

        # Anti-camping timeout
        if self.idle_steps > 120:
            shaped_reward -= 20.0
            terminated = True

        if terminated and not flag:
            shaped_reward -= 50.0

        if flag:
            shaped_reward += 500.0

        self.prev_x = current_x
        self.prev_time = current_time

        return np.stack(self.frames, axis=0), shaped_reward, terminated, truncated, info
