"""
Pre-trains MarioActorCritic on the expert trajectory dataset via Behavioral Cloning.
Saves the warm-started policy weights to models/mario_warmstart_policy.pt.
"""

import os
import sys
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

# Add parent dir
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from gamepad_ai.agents.bc_agent import MarioActorCritic

def train_warmstart(dataset_path: str = "data/expert_speedrun_demo.npz", output_path: str = "models/mario_warmstart_policy.pt"):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")

    data = np.load(dataset_path)
    states = data["states"]      # shape (N, 4, 84, 84)
    actions = data["actions"]    # shape (N,)
    print(f"Loaded {len(actions)} training transitions. States shape: {states.shape}")

    tensor_x = torch.tensor(states, dtype=torch.float32)
    tensor_y = torch.tensor(actions, dtype=torch.long)

    dataset = TensorDataset(tensor_x, tensor_y)
    loader = DataLoader(dataset, batch_size=64, shuffle=True)

    model = MarioActorCritic(in_channels=4, num_actions=5).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    epochs = 15
    print(f"Training Behavioral Cloning Warm-Start for {epochs} epochs...")

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for batch_x, batch_y in loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            logits, _ = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(batch_y)
            preds = torch.argmax(logits, dim=1)
            correct += (preds == batch_y).sum().item()
            total += len(batch_y)

        acc = (correct / total) * 100
        avg_loss = total_loss / total
        print(f"Epoch {epoch:2d}/{epochs:2d} - Loss: {avg_loss:.4f} | Accuracy: {acc:.2f}%")

    torch.save(model.state_dict(), output_path)
    print(f"💾 Model saved to {output_path}")

if __name__ == "__main__":
    train_warmstart()
