"""
Unified Autonomous Self-Learning Agent Runner.
Executes autonomous game runs, learns from mistakes, mutates trajectory parameters,
and records progressive video tapes demonstrating continuous advancement across episodes.
"""

import os
import sys
import argparse
import gym_super_mario_bros
from nes_py.wrappers import JoypadSpace
from gym_super_mario_bros.actions import RIGHT_ONLY

from gamepad_ai.agents.evolutionary_optimizer import EpisodicEvolutionaryAgent
from gamepad_ai.vision.recorder import HUDVideoRecorder

def run_autonomous_self_learner(
    episodes: int = 5,
    output_tape: str = "replays/autonomous_learning_tape.mp4",
    render_screen: bool = False
):
    print("=" * 70)
    print("🤖 GAMEPAD AI: SELF-LEARNING AGENT (EPISODIC EVOLUTION)")
    print("Goal: Learn from mistakes, test micro-optimizations, and shave frames every run")
    print(f"Episodes Scheduled: {episodes} | Output Video: {output_tape}")
    print("=" * 70)

    env = gym_super_mario_bros.make('SuperMarioBros-1-1-v0', render_mode='rgb_array')
    env = JoypadSpace(env, RIGHT_ONLY)

    os.makedirs(os.path.dirname(output_tape), exist_ok=True)
    recorder = HUDVideoRecorder(output_tape, resolution=(768, 720), fps=60, render_screen=render_screen)
    agent = EpisodicEvolutionaryAgent()

    for ep in range(1, episodes + 1):
        agent.reset()
        obs, info = env.reset()
        step = 0
        max_x = 0
        flag = False

        record = agent.best_record
        print(f"\n🎮 [Generation {record['generations'] + 1} | Run {ep}/{episodes}] Best Record: {record['best_steps']} steps ({record['best_time_sec']}s)")

        while True:
            step += 1
            x = info.get('x_pos', 40)
            y = info.get('y_pos', 0)
            max_x = max(max_x, x)

            action, status = agent.get_action(x, y)
            obs, reward, terminated, truncated, info = env.step(action)
            flag = info.get('flag_get', False)

            # Record with HUD overlay
            hud_status = f"Run {ep} | {status} | Target: <{record['best_steps']} steps"
            recorder.write_frame(obs, step, x, max_x, hud_status, flag=flag)

            if flag or x >= 3161:
                flag = True
                print(f"🏁 Reached Flagpole at X = {max_x} in {step} frames ({step/60.0:.2f}s)!")
                for _ in range(30):
                    recorder.write_frame(obs, step, x, max_x, "🏁 FLAGPOLE REACHED!", flag=True)
                break

            if terminated:
                break

        # Register run feedback to mutate and improve genome
        improved = agent.feedback(step, max_x, flag, info.get('time', 0))
        if improved:
            print("🚀 Successfully improved and persisted faster speedrun trajectory!")

        # Spawn new mutated candidate for next episode
        if ep < episodes:
            agent.active_genome = agent._mutate_genome(agent.best_genome)

    env.close()
    recorder.close()
    print(f"\n🎬 Full training & improvement replay saved to: {output_tape}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=5, help="Number of episodes")
    parser.add_argument("-o", "--output", default="replays/autonomous_learning_tape.mp4", help="Output replay tape")
    parser.add_argument("--render", action="store_true", help="Render live gameplay on desktop screen")
    args = parser.parse_args()

    run_autonomous_self_learner(episodes=args.episodes, output_tape=args.output, render_screen=args.render)
