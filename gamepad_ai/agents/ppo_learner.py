"""
PPO Agent with Expert Warm-Start (Behavioral Cloning initialization).
Pre-trains the PPO feature extractor and policy head on the speedrun demonstration,
then continuously fine-tunes with Reinforcement Learning.
"""

import os
from typing import Optional
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

class SpeedrunMetricCallback(BaseCallback):
    """
    Logs and tracks episode completion times and max distance reached during RL.
    """
    def __init__(self, verbose: int = 0):
        super().__init__(verbose)
        self.episode_count = 0
        self.best_x = 0
        self.best_time = float('inf')

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        for info in infos:
            x = info.get("x_pos", 0)
            flag = info.get("flag_get", False)
            if x > self.best_x:
                self.best_x = x

            if flag:
                t = info.get("time", 0)
                print(f"🔥 RL AGENT BEAT LEVEL! In-game timer: {t} | Best X: {self.best_x}")
        return True

def pretrain_ppo_policy(
    model: PPO,
    demo_npz_path: str,
    epochs: int = 20,
    batch_size: int = 64,
    lr: float = 1e-3,
    device: Optional[torch.device] = None
) -> PPO:
    """
    Supervised pre-training (Warm-Start) of SB3 PPO Policy using the demonstration dataset.
    """
    if device is None:
        device = model.device

    print(f"Loading speedrun demonstrations from {demo_npz_path}...")
    data = np.load(demo_npz_path)
    obs = data['obs']          # Shape: (N, 4, 84, 84)
    actions = data['actions']  # Shape: (N,)

    # Normalize observations to [0, 1] float tensor
    obs_tensor = torch.tensor(obs, dtype=torch.float32) / 255.0
    act_tensor = torch.tensor(actions, dtype=torch.long)

    dataset = TensorDataset(obs_tensor, act_tensor)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    policy = model.policy
    policy.train()
    optimizer = torch.optim.Adam(policy.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    print(f"Pre-training PPO policy network for {epochs} epochs on {len(actions)} expert transitions...")
    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        correct = 0
        total = 0

        for batch_obs, batch_act in loader:
            batch_obs = batch_obs.to(device)
            batch_act = batch_act.to(device)

            optimizer.zero_grad()
            # Forward pass through policy distribution
            distribution = policy.get_distribution(batch_obs)
            logits = distribution.distribution.logits

            loss = criterion(logits, batch_act)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(batch_act)
            preds = torch.argmax(logits, dim=1)
            correct += (preds == batch_act).sum().item()
            total += len(batch_act)

        avg_loss = total_loss / total
        acc = (correct / total) * 100.0
        if epoch % 5 == 0 or epoch == 1 or epoch == epochs:
            print(f"Epoch {epoch:2d}/{epochs:2d} | CrossEntropy Loss: {avg_loss:.4f} | Accuracy: {acc:.1f}%")

    print("✅ PPO Policy network warm-started with expert demonstration weights!")
    return model
