"""
Watch the trained/learning RL agent play Super Mario Bros Level 1-1 with live HUD.
"""

import sys
import os
import time
import numpy as np
import cv2
import gym_super_mario_bros
from nes_py.wrappers import JoypadSpace
from gym_super_mario_bros.actions import RIGHT_ONLY
from stable_baselines3 import PPO

from gamepad_ai.envs.mario_env import MarioSpeedrunEnv
from gamepad_ai.vision.recorder import HUDVideoRecorder

def watch_rl_agent(
    model_path: str = "mario_rl_speedrunner.zip",
    output_tape: str = "rl_speedrun_tape.mp4",
    max_episodes: int = 3
):
    if not os.path.exists(model_path):
        print(f"Error: Model file '{model_path}' not found! Run train_rl first.")
        return

    print(f"Loading trained RL model from {model_path}...")
    model = PPO.load(model_path)

    raw_env = gym_super_mario_bros.make('SuperMarioBros-1-1-v0', render_mode='rgb_array')
    joy_env = JoypadSpace(raw_env, RIGHT_ONLY)
    env = MarioSpeedrunEnv(joy_env, frame_skip=1)

    recorder = HUDVideoRecorder(output_tape, resolution=(768, 720), fps=60)

    for episode in range(1, max_episodes + 1):
        obs, info = env.reset()
        step = 0
        max_x = 0
        total_reward = 0.0
        print(f"\n🎬 Playing Episode {episode}/{max_episodes}...")

        while True:
            step += 1
            # Predict action from 4-stacked frames using trained policy
            action, _ = model.predict(obs, deterministic=True)
            scalar_action = int(action)

            obs, reward, terminated, truncated, info = env.step(scalar_action)
            total_reward += reward

            x = info.get('x_pos', 40)
            max_x = max(max_x, x)
            flag = info.get('flag_get', False)

            # Raw RGB frame for recording
            raw_screen = raw_env.render()
            action_name = str(RIGHT_ONLY[scalar_action])
            status = f"RL POLICY ({action_name})"

            recorder.write_frame(raw_screen, step, x, max_x, status, flag=flag)

            if flag or max_x >= 3161:
                print(f"🎉 LEVEL BEATEN BY RL AGENT in {step} frames ({step/60.0:.2f}s)! Final X = {max_x}")
                for _ in range(60):
                    recorder.write_frame(raw_screen, step, x, max_x, "🏆 VICTORY!", flag=True)
                break

            if terminated or truncated:
                print(f"Episode {episode} finished at step {step} | Max X: {max_x} | Reward: {total_reward:.1f}")
                break

    env.close()
    recorder.close()
    print(f"🎬 Video replay successfully saved to: {output_tape}")

if __name__ == "__main__":
    model_file = sys.argv[1] if len(sys.argv) > 1 else "mario_rl_speedrunner.zip"
    watch_rl_agent(model_path=model_file)
