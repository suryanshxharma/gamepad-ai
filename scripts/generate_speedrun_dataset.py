"""
Generates high-speed demonstration dataset (states, actions, rewards)
from the optimal 1185-frame Level 1-1 traversal for RL warm-start.
"""

import os
import cv2
import numpy as np
import gym_super_mario_bros
from nes_py.wrappers import JoypadSpace
from gym_super_mario_bros.actions import RIGHT_ONLY
from gamepad_ai.agents.speedrunner import MarioSpeedrunner

def generate_dataset(output_path: str = "speedrun_demo.npz"):
    env = gym_super_mario_bros.make('SuperMarioBros-1-1-v0', render_mode='rgb_array')
    env = JoypadSpace(env, RIGHT_ONLY)

    agent = MarioSpeedrunner()
    obs, info = env.reset()

    frames = []
    actions = []
    rewards = []
    x_positions = []

    print("Generating optimal speedrun demonstration dataset...")
    step = 0
    while True:
        step += 1
        x = info.get('x_pos', 40)
        y = info.get('y_pos', 0)

        # Preprocess frame to 84x84 grayscale
        gray = cv2.cvtColor(obs, cv2.COLOR_RGB2GRAY)
        resized = cv2.resize(gray, (84, 84), interpolation=cv2.INTER_AREA)

        action, status = agent.get_action(x, y)
        obs, reward, terminated, truncated, info = env.step(action)

        frames.append(resized)
        actions.append(action)
        rewards.append(reward)
        x_positions.append(x)

        if info.get('flag_get', False) or x >= 3161:
            print(f"Captured {step} frames! Reached Flagpole at X = {x}")
            break

        if terminated:
            print(f"Terminated unexpectedly at step {step}, X = {x}")
            break

    env.close()

    # Create 4-frame stacks matching PPO observation space
    stacked_obs = []
    for i in range(len(frames)):
        if i < 3:
            stack = [frames[0]] * (3 - i) + frames[:i+1]
        else:
            stack = frames[i-3:i+1]
        stacked_obs.append(np.stack(stack, axis=0))

    stacked_obs = np.array(stacked_obs, dtype=np.uint8)
    actions = np.array(actions, dtype=np.int64)
    x_positions = np.array(x_positions, dtype=np.int32)

    np.savez_compressed(
        output_path,
        obs=stacked_obs,
        actions=actions,
        x_pos=x_positions
    )
    print(f"Saved dataset with {len(actions)} steps to {output_path} (Shape: {stacked_obs.shape})")

if __name__ == "__main__":
    generate_dataset()
