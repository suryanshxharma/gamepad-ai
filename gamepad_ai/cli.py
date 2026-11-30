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

def run_self_learner_cmd(args):
    from gamepad_ai.agents.self_learner import run_autonomous_self_learner
    run_autonomous_self_learner(
        episodes=args.episodes,
        output_tape=args.output
    )

def run_train_rl_cmd(args):
    from gamepad_ai.agents.train_rl import train_self_learning_speedrunner
    train_self_learning_speedrunner(
        demo_path=args.demo,
        model_save_path=args.save,
        pretrain_epochs=args.epochs,
        rl_timesteps=args.steps
    )

def run_watch_rl_cmd(args):
    from gamepad_ai.agents.watch_rl import watch_rl_agent
    watch_rl_agent(
        model_path=args.model,
        output_tape=args.output,
        max_episodes=args.episodes
    )

def main():
    parser = argparse.ArgumentParser(
        prog="gamepad-ai",
        description="Autonomous AI Game Playing, QA Playtesting & Speedrunning Framework"
    )
    subparsers = parser.add_subparsers(dest="command", help="Sub-commands")

    # 1. Autonomous Self-Learning Bot (Plays and Clears the Game)
    auto_parser = subparsers.add_parser("play", help="Run the autonomous self-learning bot to complete the game")
    auto_parser.add_argument("--episodes", type=int, default=1, help="Number of episodes to execute")
    auto_parser.add_argument("-o", "--output", default="replays/autonomous_learning_tape.mp4", help="Output MP4 replay file")

    # 2. Optimal Speedrunner
    sr_parser = subparsers.add_parser("speedrun", help="Run the optimal Mario 1-1 speedrunner")
    sr_parser.add_argument("-o", "--output", default="speedrun_tape.mp4", help="Output MP4 replay file")

    # 3. Warm-Start RL Training
    train_parser = subparsers.add_parser("train-rl", help="Warm-start and train self-improving RL agent")
    train_parser.add_argument("--demo", default="speedrun_demo.npz", help="Demonstration npz path")
    train_parser.add_argument("--steps", type=int, default=10000, help="RL fine-tuning steps")
    train_parser.add_argument("--epochs", type=int, default=15, help="Warm-start pretraining epochs")
    train_parser.add_argument("--save", default="mario_rl_speedrunner.zip", help="Model checkpoint path")

    # 4. Watch Trained RL Agent
    watch_parser = subparsers.add_parser("watch-rl", help="Watch trained RL agent play")
    watch_parser.add_argument("--model", default="mario_rl_speedrunner.zip", help="Model checkpoint path")
    watch_parser.add_argument("-o", "--output", default="rl_speedrun_tape.mp4", help="Output MP4 replay file")
    watch_parser.add_argument("--episodes", type=int, default=3, help="Number of test episodes")

    args = parser.parse_args()
    if args.command == "play":
        run_self_learner_cmd(args)
    elif args.command == "speedrun":
        run_speedrunner_cmd(args)
    elif args.command == "train-rl":
        run_train_rl_cmd(args)
    elif args.command == "watch-rl":
        run_watch_rl_cmd(args)
    else:
        parser.print_help()
        sys.exit(0)

if __name__ == "__main__":
    main()
