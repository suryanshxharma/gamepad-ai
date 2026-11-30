"""
Interactive Learning Loop for Gamepad AI.
Watches the bot start from scratch, die to hazards, learn from mistakes,
and record a progression video showing how each death leads to adaptation.
"""

import os
import sys
import argparse
import gym_super_mario_bros
from nes_py.wrappers import JoypadSpace
from gym_super_mario_bros.actions import RIGHT_ONLY

from gamepad_ai.agents.episodic_learner import EpisodicMemoryAgent
from gamepad_ai.vision.recorder import HUDVideoRecorder

def run_adaptive_learning_session(
    max_episodes: int = 15,
    output_video: str = "replays/live_adaptation_learning.mp4",
    from_scratch: bool = False,
    render_screen: bool = False
):
    print("=" * 70)
    print("🧠 GAMEPAD AI: TRUE ADAPTIVE LEARNING ENGINE")
    print("Bot starts with naive actions -> Dies -> Learns from Mistakes -> Solves Obstacles")
    print("=" * 70)

    memory_agent = EpisodicMemoryAgent()
    if from_scratch:
        print("Clearing prior memory: Starting learning completely from scratch!")
        memory_agent.clear_memory()

    env = gym_super_mario_bros.make('SuperMarioBros-1-1-v0', render_mode='rgb_array')
    env = JoypadSpace(env, RIGHT_ONLY)

    recorder = HUDVideoRecorder(output_video, resolution=(768, 720), fps=60, render_screen=render_screen)

    episode = 0
    max_distance_seen = 0

    while episode < max_episodes:
        episode += 1
        obs, info = env.reset()
        memory_agent.reset_episode()
        step = 0
        ep_max_x = 0
        flag = False
        prev_x = 40
        stuck_counter = 0

        print(f"\n▶️ [RUN #{episode}] Mario starting traversal...")
        while step < 1400:
            step += 1
            x = info.get('x_pos', 40)
            y = info.get('y_pos', 0)
            ep_max_x = max(ep_max_x, x)

            action, status = memory_agent.get_action(x, y, step)
            obs, reward, terminated, truncated, info = env.step(action)

            # Record telemetry
            hud_status = f"Run {episode} | {status}"
            flag = info.get('flag_get', False)
            recorder.write_frame(obs, step, x, ep_max_x, hud_status, flag=flag)

            # Detect if Mario is stuck against a wall/pipe
            if x == prev_x:
                stuck_counter += 1
            else:
                stuck_counter = 0
            prev_x = x

            if flag or x >= 3161:
                flag = True
                print(f"🏆 [RUN #{episode}] SUCCESS! FLAGPOLE REACHED AT X = {x} in {step} frames ({step/60.0:.2f}s)!")
                for _ in range(60):
                    recorder.write_frame(obs, step, x, ep_max_x, f"🏆 RUN {episode}: LEVEL BEATEN!", flag=True)
                break

            if terminated or stuck_counter >= 45:
                failure_reason = "DIED" if terminated else "BLOCKED BY OBSTACLE"
                fail_x = info.get('x_pos', ep_max_x)
                print(f"💥 [RUN #{episode}] {failure_reason} at X = {fail_x} (Step {step})")
                for _ in range(20):
                    recorder.write_frame(obs, step, fail_x, ep_max_x, f"💥 {failure_reason} AT X={fail_x} - ADAPTING...")

                # Trigger adaptation from mistake
                learned = memory_agent.learn_from_death(fail_x, step)
                if not learned:
                    print("⚠️ Could not adapt past this obstacle.")
                break

        max_distance_seen = max(max_distance_seen, ep_max_x)
        if flag:
            print(f"\n🎉 AGENT HAS MASTERED LEVEL 1-1 AFTER {episode} EPISODES OF LEARNING!")
            break

    env.close()
    recorder.close()
    print(f"\n🎬 Full adaptation session saved to: {output_video}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=10, help="Max learning runs")
    parser.add_argument("-o", "--output", default="replays/live_adaptation_learning.mp4", help="Output replay video")
    parser.add_argument("--scratch", action="store_true", help="Start from zero memory")
    parser.add_argument("--render", action="store_true", help="Render live gameplay on desktop screen")
    args = parser.parse_args()

    run_adaptive_learning_session(max_episodes=args.episodes, output_video=args.output, from_scratch=args.scratch, render_screen=args.render)
