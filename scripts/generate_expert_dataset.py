"""
Generates an expert trajectory dataset for Level 1-1 by running the optimal speedrunner agent.
Saves observations (4x84x84 stacked grayscale) and actions (RIGHT_ONLY) into an .npz archive.
"""

import os
import sys
import numpy as np
import gym_super_mario_bros
from nes_py.wrappers import JoypadSpace
from gym_super_mario_bros.actions import RIGHT_ONLY

# Add parent dir to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from gamepad_ai.envs.mario_env import MarioSpeedrunEnv
from gamepad_ai.agents.speedrunner import MarioSpeedrunner

def generate_dataset(output_path: str = "data/expert_speedrun_demo.npz"):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    raw_env = gym_super_mario_bros.make('SuperMarioBros-1-1-v0', render_mode='rgb_array')
    raw_env = JoypadSpace(raw_env, RIGHT_ONLY)
    # Using frame_skip=1 so the RL policy has fine-grained frame-level control
    env = MarioSpeedrunEnv(raw_env, frame_skip=1)

    agent = MarioSpeedrunner()
    obs, info = env.reset()

    states = []
    actions = []
    x_positions = []

    step = 0
    while True:
        step += 1
        x = info.get('x_pos', 40)
        y = info.get('y_pos', 0)

        act, status = agent.get_action(x, y)
        states.append(obs)
        actions.append(act)
        x_positions.append(x)

        obs, reward, terminated, truncated, info = env.step(act)
        flag = info.get('flag_get', False)

        if flag or info.get('x_pos', 0) >= 3161:
            print(f"🎉 Expert run captured! Frames: {step}, Final X: {info.get('x_pos')}")
            break

        if terminated:
            print(f"Expert run terminated early at step {step}, X: {info.get('x_pos')}")
            break

    env.close()

    states = np.array(states, dtype=np.uint8)
    actions = np.array(actions, dtype=np.int64)
    x_positions = np.array(x_positions, dtype=np.int32)

    np.savez_compressed(output_path, states=states, actions=actions, x_positions=x_positions)
    print(f"💾 Saved {len(actions)} expert transition steps to {output_path}")

if __name__ == "__main__":
    generate_dataset()
