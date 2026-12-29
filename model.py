"""Minimal PointNet-style classifier (order-invariant via max-pool)."""
import torch
import torch.nn as nn
import numpy as np


class MiniPointNet(nn.Module):
    def __init__(self, n_classes=3):
        super().__init__()
        self.mlp1 = nn.Sequential(
            nn.Linear(3, 64), nn.ReLU(),
            nn.Linear(64, 128), nn.ReLU(),
            nn.Linear(128, 256), nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, n_classes),
        )

    def forward(self, pts):
        # pts: (B, N, 3)
        x = self.mlp1(pts)          # (B, N, 256)
        x = torch.max(x, dim=1)[0]  # (B, 256) global feature via symmetric max-pool
        return self.head(x)


def to_batch(list_of_pointclouds, n_sample=256):
    """Pad/subsample each point cloud to fixed size n_sample for batching."""
    out = np.zeros((len(list_of_pointclouds), n_sample, 3), dtype=np.float32)
    for i, pc in enumerate(list_of_pointclouds):
        n = len(pc)
        if n >= n_sample:
            idx = np.random.choice(n, n_sample, replace=False)
        else:
            idx = np.random.choice(n, n_sample, replace=True)
        out[i] = pc[idx]
    return torch.from_numpy(out)
