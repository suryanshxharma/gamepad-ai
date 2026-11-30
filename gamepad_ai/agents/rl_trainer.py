"""
Self-Improving RL Speedrunner for Gamepad AI.
Uses Policy Gradient with Actor-Critic Warm-Starting and records video progression
whenever the agent achieves a new best distance or faster clear time.
"""

import os
import time
import json
from typing import Optional, List, Dict, Any
import numpy as np
import torch
import torch.nn as nn
import cv2
import gym_super_mario_bros
from nes_py.wrappers import JoypadSpace
from gym_super_mario_bros.actions import RIGHT_ONLY

from gamepad_ai.envs.mario_env import MarioSpeedrunEnv
from gamepad_ai.agents.bc_agent import MarioActorCritic

class RLSpeedrunnerTrainer:
    def __init__(
        self,
        warmstart_weights: Optional[str] = "models/mario_warmstart_policy.pt",
        lr: float = 3e-4,
        gamma: float = 0.99,
        replays_dir: str = "replays"
    ):
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        self.model = MarioActorCritic(in_channels=4, num_actions=5).to(self.device)
        self.gamma = gamma
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.replays_dir = replays_dir
        os.makedirs(replays_dir, exist_ok=True)

        if warmstart_weights and os.path.exists(warmstart_weights):
            print(f"Loading warm-start policy from {warmstart_weights}...")
            self.model.load_state_dict(torch.load(warmstart_weights, map_location=self.device))
            print("✓ Policy initialized with expert demonstration prior.")

        self.best_x = 0
        self.best_time_steps = float('inf')
        self.progression_log: List[Dict[str, Any]] = []

    def train_episodes(self, num_episodes: int = 10, max_steps: int = 1500):
        raw_env = gym_super_mario_bros.make('SuperMarioBros-1-1-v0', render_mode='rgb_array')
        raw_env = JoypadSpace(raw_env, RIGHT_ONLY)
        env = MarioSpeedrunEnv(raw_env, frame_skip=1)

        print("=" * 65)
        print("🧠 STARTING REINFORCEMENT LEARNING WITH PROGRESSION RECORDING")
        print("=" * 65)

        for episode in range(1, num_episodes + 1):
            obs, info = env.reset()
            states, actions, rewards, log_probs, values, raw_frames = [], [], [], [], [], []

            episode_reward = 0.0
            max_ep_x = 0
            flag_reached = False
            step = 0

            while step < max_steps:
                step += 1
                tensor_obs = torch.tensor(np.expand_dims(obs, axis=0), dtype=torch.float32, device=self.device)
                logits, value = self.model(tensor_obs)
                dist = torch.distributions.Categorical(logits=logits)
                action = dist.sample()

                next_obs, reward, terminated, truncated, info = env.step(action.item())

                x = info.get('x_pos', 40)
                max_ep_x = max(max_ep_x, x)
                flag = info.get('flag_get', False)
                if flag or max_ep_x >= 3161:
                    flag_reached = True

                # Record step data
                states.append(tensor_obs)
                actions.append(action)
                rewards.append(reward)
                log_probs.append(dist.log_prob(action))
                values.append(value)
                raw_frames.append(raw_env.render())

                obs = next_obs
                episode_reward += reward

                if terminated or flag_reached:
                    break

            # Compute Policy Gradient & Value Loss (A2C update)
            returns = []
            R = 0.0
            for r in reversed(rewards):
                R = r + self.gamma * R
                returns.insert(0, R)

            returns = torch.tensor(returns, dtype=torch.float32, device=self.device)
            # Normalize returns for stability
            if len(returns) > 1 and returns.std() > 1e-5:
                returns = (returns - returns.mean()) / (returns.std() + 1e-7)

            policy_losses = []
            value_losses = []

            for log_prob, val, ret in zip(log_probs, values, returns):
                advantage = ret - val.item()
                policy_losses.append(-log_prob * advantage)
                value_losses.append(nn.functional.smooth_l1_loss(val.squeeze(), ret))

            self.optimizer.zero_grad()
            total_loss = torch.stack(policy_losses).sum() + 0.5 * torch.stack(value_losses).sum()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=0.5)
            self.optimizer.step()

            # Progression Evaluation
            improved = False
            reason = ""

            if max_ep_x > self.best_x:
                improved = True
                reason = f"New Record Distance: {max_ep_x}/3161"
                self.best_x = max_ep_x

            if flag_reached and step < self.best_time_steps:
                improved = True
                time_s = step / 60.0
                reason = f"New Record Speed: {step} frames ({time_s:.2f}s)!"
                self.best_time_steps = step

            print(f"Episode {episode:3d} | Steps: {step:4d} | Max X: {max_ep_x:4d} | Reward: {episode_reward:7.1f} | Flag: {flag_reached}")

            # Record replay tape if the agent improved or reached milestone
            if improved or episode == 1:
                clip_name = f"progression_ep_{episode:03d}_x_{max_ep_x}.mp4"
                clip_path = os.path.join(self.replays_dir, clip_name)
                self._save_replay(raw_frames, clip_path, episode, max_ep_x, step, reason)
                print(f"🎬 Recorded progression milestone: {clip_path} ({reason})")

                self.progression_log.append({
                    "episode": episode,
                    "steps": step,
                    "max_x": max_ep_x,
                    "flag": flag_reached,
                    "video": clip_path,
                    "reason": reason
                })

        env.close()

        # Save training progression log
        log_file = os.path.join(self.replays_dir, "progression_history.json")
        with open(log_file, "w") as f:
            json.dump(self.progression_log, f, indent=2)
        print(f"📊 Saved complete progression history to {log_file}")

    def _save_replay(
        self,
        frames: List[np.ndarray],
        filepath: str,
        episode: int,
        max_x: int,
        total_steps: int,
        reason: str
    ):
        if not frames:
            return
        h, w = 720, 768
        writer = cv2.VideoWriter(filepath, cv2.VideoWriter_fourcc(*'mp4v'), 60, (w, h))

        for idx, f in enumerate(frames):
            resized = cv2.resize(f, (w, h), interpolation=cv2.INTER_NEAREST)
            bgr = cv2.cvtColor(resized, cv2.COLOR_RGB2BGR)

            time_s = idx / 60.0
            hud_text = f"RL LEARNING | Ep: {episode} | Step: {idx}/{total_steps} ({time_s:.2f}s) | X: {max_x}/3161"
            cv2.putText(bgr, hud_text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            if reason:
                cv2.putText(bgr, f"MILESTONE: {reason}", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)

            writer.write(bgr)

        writer.release()
