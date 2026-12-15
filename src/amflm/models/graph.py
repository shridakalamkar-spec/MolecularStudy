"""Bond-aware message-passing encoder.

Update, for each message-passing step t:

    e_uv = GELU(W_bond b_uv + c_bond)
    h_v^0 = GELU(W_atom x_v + c_atom)
    m_v^{t+1} = sum_{u in N(v)} MLP([h_u^t ; h_v^t ; e_uv])
    h_v^{t+1} = GRU(Dropout(m_v^{t+1}), h_v^t)

``N(v)`` is the set of atoms bonded to v. Each chemical bond is stored as
two directed edges, and there are no self-loops. ``MLP`` is Linear-GELU-Linear.
The caller mean-pools node states and applies the learned fusion projection.
"""

from __future__ import annotations

import torch
from torch import nn


class MPNNLayer(nn.Module):
    def __init__(self, hidden: int, dropout: float) -> None:
        super().__init__()
        self.message = nn.Sequential(
            nn.Linear(hidden * 3, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
        )
        self.update = nn.GRUCell(hidden, hidden)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        h: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        if edge_index.numel() == 0:
            aggregated = torch.zeros_like(h)
        else:
            source = edge_index[0]
            destination = edge_index[1]
            message = self.message(torch.cat([h[source], h[destination], edge_attr], dim=-1))
            aggregated = torch.zeros_like(h)
            aggregated.index_add_(0, destination, message)
        return self.update(self.dropout(aggregated), h)


class BondMPNN(nn.Module):
    def __init__(
        self,
        atom_dim: int,
        bond_dim: int,
        hidden: int,
        n_layers: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden
        self.atom_encoder = nn.Sequential(nn.Linear(atom_dim, hidden), nn.GELU())
        self.bond_encoder = nn.Sequential(nn.Linear(bond_dim, hidden), nn.GELU())
        self.layers = nn.ModuleList(MPNNLayer(hidden, dropout) for _ in range(n_layers))

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        h = self.atom_encoder(x)
        if edge_index.numel() == 0:
            embedded_edges = h.new_zeros((0, self.hidden_size))
        else:
            embedded_edges = self.bond_encoder(edge_attr)
        for layer in self.layers:
            h = layer(h, edge_index, embedded_edges)
        return h
