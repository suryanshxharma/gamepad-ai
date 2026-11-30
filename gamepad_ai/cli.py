"""
Gamepad AI unified command-line interface.
"""

import argparse
import sys
import os

def run_speedrunner_cmd(args):
    import gym_super_mario_bros
    from nes_py.wrappers import JoypadSpace
    from gym_super_mario_bros.actions import RIGHT_ONLY
    from gamepad_ai.agents.speedrunner import MarioSpeedrunner
    from gamepad_ai.vision.recorder import HUDVideoRecorder

    output_file = args.output or "speedrun_tape.mp4"
    print(f"⚡ Starting Gamepad AI Speedrunner on SuperMarioBros-1-1-v0 (Output: {output_file})...")

    env = gym_super_mario_bros.make('SuperMarioBros-1-1-v0', render_mode='rgb_array')
    env = JoypadSpace(env, RIGHT_ONLY)

    agent = MarioSpeedrunner()
    recorder = HUDVideoRecorder(output_file, resolution=(768, 720), fps=60)

    obs, info = env.reset()
    max_x = 0
    step = 0

    while True:
        step += 1
        x = info.get('x_pos', 40)
        y = info.get('y_pos', 0)
        max_x = max(max_x, x)

        action, status = agent.get_action(x, y)
        obs, reward, terminated, truncated, info = env.step(action)

        flag = info.get('flag_get', False)
        x_now = info.get('x_pos', max_x)
        max_x = max(max_x, x_now)

        recorder.write_frame(obs, step, x_now, max_x, status, flag=flag)

        if flag or max_x >= 3161:
            print(f"🎉 LEVEL CLEARED in {step} frames ({step/60.0:.2f}s)! Flag reached at X = {max_x}")
            for _ in range(60):
                recorder.write_frame(obs, step, x_now, max_x, "VICTORY", flag=True)
            break

        if terminated:
            print(f"Run ended at step {step}, X = {max_x}")
            break

    env.close()
    recorder.close()
    print(f"🎬 Video replay successfully saved to: {output_file}")

def run_learn_cmd(args):
    from gamepad_ai.agents.rl_trainer import RLSpeedrunnerTrainer
    episodes = args.episodes or 5
    trainer = RLSpeedrunnerTrainer(
        warmstart_weights=args.warmstart,
        replays_dir=args.replays_dir
    )
    trainer.train_episodes(num_episodes=episodes)

def main():
    parser = argparse.ArgumentParser(
        prog="gamepad-ai",
        description="Autonomous AI Game Playing, QA Playtesting & Speedrunning Framework"
    )
    subparsers = parser.add_subparsers(dest="command", help="Sub-commands")

    # Speedrun command
    sr_parser = subparsers.add_parser("speedrun", help="Run the optimal Mario 1-1 speedrunner")
    sr_parser.add_argument("-o", "--output", default="speedrun_tape.mp4", help="Output MP4 replay file")

    # Learn command
    learn_parser = subparsers.add_parser("learn", help="Train self-improving RL agent and record progression videos")
    learn_parser.add_argument("-e", "--episodes", type=int, default=5, help="Number of training episodes")
    learn_parser.add_argument("--warmstart", default="models/mario_warmstart_policy.pt", help="Path to warmstart weights")
    learn_parser.add_argument("--replays-dir", default="replays", help="Directory to save milestone progression videos")

    args = parser.parse_args()
    if args.command == "speedrun":
        run_speedrunner_cmd(args)
    elif args.command == "learn":
        run_learn_cmd(args)
    else:
        parser.print_help()
        sys.exit(0)

if __name__ == "__main__":
    main()
