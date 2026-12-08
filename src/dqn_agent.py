"""DQN agent (with optional Double-DQN target evaluation) for resource allocation.

Algorithm restrictions honoured: DQN family only. Double DQN = the allowed
improvement. No PPO/A2C/DDPG/SAC/etc.
"""

from __future__ import annotations

import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


class QNetwork(nn.Module):
    def __init__(self, state_dim: int, num_actions: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, num_actions),
        )

    def forward(self, x):
        return self.net(x)


class ReplayBuffer:
    def __init__(self, capacity: int = 50_000, seed: int = 0):
        self.buf = deque(maxlen=capacity)
        self.rng = random.Random(seed)

    def push(self, s, a, r, s2, done):
        self.buf.append((s, a, r, s2, done))

    def sample(self, batch_size: int):
        batch = self.rng.sample(self.buf, batch_size)
        s, a, r, s2, d = zip(*batch)
        return (torch.as_tensor(np.array(s), dtype=torch.float32),
                torch.as_tensor(a, dtype=torch.int64).unsqueeze(1),
                torch.as_tensor(r, dtype=torch.float32).unsqueeze(1),
                torch.as_tensor(np.array(s2), dtype=torch.float32),
                torch.as_tensor(d, dtype=torch.float32).unsqueeze(1))

    def __len__(self):
        return len(self.buf)


class DQNAgent:
    def __init__(self, state_dim: int, num_actions: int, seed: int = 0,
                 lr: float = 1e-3, gamma: float = 0.99,
                 batch_size: int = 64, buffer_capacity: int = 50_000,
                 target_sync: int = 500, double_dqn: bool = True):
        self.num_actions = num_actions
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_sync = target_sync
        self.double_dqn = double_dqn
        self.train_steps = 0

        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)

        self.q = QNetwork(state_dim, num_actions)
        self.target = QNetwork(state_dim, num_actions)
        self.target.load_state_dict(self.q.state_dict())
        self.target.eval()

        self.opt = optim.Adam(self.q.parameters(), lr=lr)
        self.loss_fn = nn.SmoothL1Loss()  # Huber
        self.buffer = ReplayBuffer(buffer_capacity, seed=seed)

    def act(self, state: np.ndarray, epsilon: float, greedy: bool = False) -> int:
        if not greedy and np.random.rand() < epsilon:
            return np.random.randint(self.num_actions)
        with torch.no_grad():
            s = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)
            return int(self.q(s).argmax(dim=1).item())

    def remember(self, s, a, r, s2, done):
        self.buffer.push(s, a, r, s2, float(done))

    def update(self) -> float | None:
        if len(self.buffer) < max(self.batch_size, 500):
            return None
        s, a, r, s2, d = self.buffer.sample(self.batch_size)
        q_sa = self.q(s).gather(1, a)
        with torch.no_grad():
            if self.double_dqn:
                next_actions = self.q(s2).argmax(dim=1, keepdim=True)
                next_q = self.target(s2).gather(1, next_actions)
            else:
                next_q = self.target(s2).max(dim=1, keepdim=True).values
            target = r + self.gamma * (1.0 - d) * next_q
        loss = self.loss_fn(q_sa, target)
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), 10.0)
        self.opt.step()
        self.train_steps += 1
        if self.train_steps % self.target_sync == 0:
            self.target.load_state_dict(self.q.state_dict())
        return float(loss.item())

    def save(self, path: str):
        torch.save({"q_state_dict": self.q.state_dict(),
                    "state_dim": self.q.net[0].in_features,
                    "num_actions": self.num_actions}, path)

    def load(self, path: str):
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        self.q.load_state_dict(ckpt["q_state_dict"])
        self.target.load_state_dict(ckpt["q_state_dict"])
        self.q.eval()

