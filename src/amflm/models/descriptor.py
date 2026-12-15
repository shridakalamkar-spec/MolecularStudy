"""Two-layer MLP encoder for a fixed fingerprint vector. Manuscript Eq. (4)."""

from __future__ import annotations

from torch import nn


class DescriptorEncoder(nn.Module):
    def __init__(self, in_dim: int, hidden: int, dropout: float) -> None:
        super().__init__()
        self.hidden_size = hidden
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.GELU(),
        )

    def forward(self, fingerprint):
        return self.net(fingerprint)
