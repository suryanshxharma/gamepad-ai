"""
Behavioral Cloning ConvNet agent for Mario.
"""

import torch
import torch.nn as nn
import numpy as np

class MarioPolicyNet(nn.Module):
    def __init__(self, num_actions: int = 7):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.Flatten()
        )
        self.fc = nn.Sequential(
            nn.Linear(64 * 7 * 7, 512),
            nn.ReLU(),
            nn.Linear(512, num_actions)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.conv(x))

    def predict(self, frame: np.ndarray, device: torch.device) -> int:
        import cv2
        resized = cv2.resize(frame, (84, 84))
        tensor = torch.tensor(resized, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0) / 255.0
        tensor = tensor.to(device)
        with torch.no_grad():
            logits = self(tensor)
            return int(torch.argmax(logits, dim=1).item())
