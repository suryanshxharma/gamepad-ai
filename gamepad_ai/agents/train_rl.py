"""
End-to-end self-improving Reinforcement Learning pipeline:
1. Warm-starts PPO with the 19.75s expert demonstration.
2. Trains with PPO to micro-optimize timing and rewards.
3. Periodically saves checkpoints and evaluates progress.
"""

import os
import argparse
import gym_super_mario_bros
from nes_py.wrappers import JoypadSpace
from gym_super_mario_bros.actions import RIGHT_ONLY
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from gamepad_ai.envs.mario_env import MarioSpeedrunEnv
from gamepad_ai.agents.ppo_learner import pretrain_ppo_policy, SpeedrunMetricCallback

def make_env():
    def _init():
        raw_env = gym_super_mario_bros.make('SuperMarioBros-1-1-v0', render_mode='rgb_array')
        joy_env = JoypadSpace(raw_env, RIGHT_ONLY)
        env = MarioSpeedrunEnv(joy_env, frame_skip=1)
        return env
    return _init

def train_self_learning_speedrunner(
    demo_path: str = "speedrun_demo.npz",
    model_save_path: str = "mario_rl_speedrunner.zip",
    pretrain_epochs: int = 40,
    rl_timesteps: int = 15000,
    learning_rate: float = 1e-4
):
    print("=" * 65)
    print("🧠 GAMEPAD AI: SELF-LEARNING RL SPEEDRUNNER PIPELINE")
    print("=" * 65)

    vec_env = DummyVecEnv([make_env()])

    # Initialize PPO model with CnnPolicy (4 stacked 84x84 frames)
    model = PPO(
        policy="CnnPolicy",
        env=vec_env,
        learning_rate=learning_rate,
        n_steps=512,
        batch_size=64,
        n_epochs=4,
        gamma=0.99,
        ent_coef=0.005,
        verbose=1
    )

    # Step 1: Expert Demonstration Warm-Start (Behavioral Cloning initialization)
    if os.path.exists(demo_path):
        model = pretrain_ppo_policy(
            model=model,
            demo_npz_path=demo_path,
            epochs=pretrain_epochs,
            batch_size=32,
            lr=1e-3
        )
    else:
        print(f"Warning: Demo path {demo_path} not found. Skipping warm-start.")

    # Step 2: RL Training & Fine-Tuning
    if rl_timesteps > 0:
        print(f"\n🚀 Beginning PPO RL training for {rl_timesteps} environment steps...")
        callback = SpeedrunMetricCallback()
        model.learn(total_timesteps=rl_timesteps, callback=callback)

    # Step 3: Save checkpoint
    model.save(model_save_path)
    print(f"\n💾 Model successfully saved to {model_save_path}!")
    vec_env.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", default="speedrun_demo.npz", help="Path to demonstration npz")
    parser.add_argument("--steps", type=int, default=10000, help="RL training steps")
    parser.add_argument("--epochs", type=int, default=30, help="Warm-start pretraining epochs")
    parser.add_argument("--save", default="mario_rl_speedrunner.zip", help="Model save file")
    args = parser.parse_args()

    train_self_learning_speedrunner(
        demo_path=args.demo,
        model_save_path=args.save,
        pretrain_epochs=args.epochs,
        rl_timesteps=args.steps
    )
