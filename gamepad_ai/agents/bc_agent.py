"""
PyTorch Actor-Critic & Policy Architecture for Mario.
Compatible with 4-channel stacked 84x84 inputs and RIGHT_ONLY (5 actions).
Supports Behavioral Cloning pre-training and warm-starting RL policies.
"""

from typing import Tuple
import torch
import torch.nn as nn
import numpy as np

class MarioActorCritic(nn.Module):
    def __init__(self, in_channels: int = 4, num_actions: int = 5):
        super().__init__()
        # Nature CNN Feature Extractor
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.Flatten()
        )
        self.fc = nn.Sequential(
            nn.Linear(64 * 7 * 7, 512),
            nn.ReLU()
        )

        # Actor head (action logits)
        self.actor = nn.Linear(512, num_actions)

        # Critic head (state value estimate)
        self.critic = nn.Linear(512, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self.fc(self.features(x / 255.0))
        logits = self.actor(feat)
        value = self.critic(feat)
        return logits, value

    def act(self, obs: np.ndarray, device: torch.device, deterministic: bool = False) -> int:
        if obs.ndim == 3:
            obs = np.expand_dims(obs, axis=0)
        tensor = torch.tensor(obs, dtype=torch.float32, device=device)
        with torch.no_grad():
            logits, _ = self(tensor)
            if deterministic:
                return int(torch.argmax(logits, dim=1).item())
            probs = torch.softmax(logits, dim=1)
            dist = torch.distributions.Categorical(probs)
            return int(dist.sample().item())
