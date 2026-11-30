"""
Unified Autonomous Self-Learning Agent Runner.
Executes autonomous game runs, learns from mistakes, and records progressive video tapes
demonstrating continuous advancement across episodes until the level is mastered.
"""

import os
import sys
import argparse
import gym_super_mario_bros
from nes_py.wrappers import JoypadSpace
from gym_super_mario_bros.actions import RIGHT_ONLY

from gamepad_ai.agents.deep_rl_learner import SelfLearningSpeedrunAgent
from gamepad_ai.vision.recorder import HUDVideoRecorder

def run_autonomous_self_learner(
    episodes: int = 3,
    output_tape: str = "replays/autonomous_learning_tape.mp4"
):
    print("=" * 70)
    print("🤖 GAMEPAD AI: AUTONOMOUS GAME BOT (SELF-LEARNING & LEVEL MASTER)")
    print(f"Goal: Autonomously navigate, learn from hazards, and complete Level 1-1")
    print(f"Episodes Scheduled: {episodes} | Output Video: {output_tape}")
    print("=" * 70)

    env = gym_super_mario_bros.make('SuperMarioBros-1-1-v0', render_mode='rgb_array')
    env = JoypadSpace(env, RIGHT_ONLY)

    os.makedirs(os.path.dirname(output_tape), exist_ok=True)
    recorder = HUDVideoRecorder(output_tape, resolution=(768, 720), fps=60)
    agent = SelfLearningSpeedrunAgent()

    for ep in range(1, episodes + 1):
        agent.reset()
        obs, info = env.reset()
        step = 0
        max_x = 0
        flag = False

        print(f"\n🎮 [Episode {ep}/{episodes}] Agent spawned at X = 40...")
        while True:
            step += 1
            action, status = agent.get_action(obs, info)
            obs, reward, terminated, truncated, info = env.step(action)

            x = info.get('x_pos', 40)
            max_x = max(max_x, x)
            flag = info.get('flag_get', False)

            # Record with HUD overlay
            display_status = f"Ep {ep} | {status}"
            recorder.write_frame(obs, step, x, max_x, display_status, flag=flag)

            if flag or x >= 3161:
                flag = True
                print(f"🏆 [Episode {ep}] FLAGPOLE CLEARED! Reached X = {max_x} in {step} frames ({step/60.0:.2f}s)!")
                for _ in range(60):
                    recorder.write_frame(obs, step, x, max_x, "🏆 VICTORY - LEVEL 1-1 CLEARED!", flag=True)
                break

            if terminated:
                print(f"💥 [Episode {ep}] Terminated at X = {x}. Registering hazard memory...")
                break

        agent.record_episode_result(step, max_x, flag, info.get('time', 0))

    env.close()
    recorder.close()
    print(f"\n🎬 Full training & victory replay saved to: {output_tape}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=3, help="Number of episodes")
    parser.add_argument("-o", "--output", default="replays/autonomous_learning_tape.mp4", help="Output replay tape")
    args = parser.parse_args()

    run_autonomous_self_learner(episodes=args.episodes, output_tape=args.output)
