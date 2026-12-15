"""Adaptive gating and token-to-atom cross-modal attention.

Gating implements manuscript Eqs. (5) and (6) with GELU as sigma:

    alpha = softmax(W2 GELU(W1 [h_s; h_g; h_d] + b1) + b2)
    h_fusion = alpha_s h_s + alpha_g h_g + alpha_d h_d

The vector form of Eq. (7) is degenerate: for one query vector and one key
vector, Q K^T is a scalar and softmax of a scalar is 1, so the expression
collapses to a linear map of the graph vector. This module implements the
multi-head sequence form the manuscript asks to be reported instead.

    Q_i = H_s W_Q^i     H_s is the SMILES token sequence
    K_i = H_g W_K^i     H_g is the atom-state sequence
    V_i = H_g W_V^i
    head_i = softmax(Q_i K_i^T / sqrt(d_k), with pad keys removed) V_i
    H = Concat(head_i) W_O
    h_cross = LayerNorm(masked_mean over non-pad tokens of H)

Head concatenation and ``W_O`` are ``nn.MultiheadAttention``. Eight heads are
the reference setting when the fusion width is 256.
"""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class Projection(nn.Module):
    """Linear map into the shared fusion width, followed by LayerNorm."""

    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.linear(x))


class AdaptiveGate(nn.Module):
    def __init__(self, dim: int, n_modalities: int, hidden: int | None = None) -> None:
        super().__init__()
        hidden = dim if hidden is None else hidden
        self.fc1 = nn.Linear(dim * n_modalities, hidden)
        self.fc2 = nn.Linear(hidden, n_modalities)

    def forward(self, modalities: list[torch.Tensor]) -> torch.Tensor:
        hidden = F.gelu(self.fc1(torch.cat(modalities, dim=-1)))
        return torch.softmax(self.fc2(hidden), dim=-1)


class CrossModalAttention(nn.Module):
    def __init__(self, dim: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        self.attention = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(dim)

    def forward(
        self,
        smiles_tokens: torch.Tensor,
        smiles_pad: torch.Tensor,
        atom_states: torch.Tensor,
        atom_pad: torch.Tensor,
    ) -> torch.Tensor:
        attended, _ = self.attention(
            query=smiles_tokens,
            key=atom_states,
            value=atom_states,
            key_padding_mask=atom_pad,
            need_weights=False,
        )
        valid = (~smiles_pad).unsqueeze(-1).type_as(attended)
        pooled = (attended * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)
        return self.norm(pooled)


def masked_mean(tokens: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    """``valid_mask`` is 1 for real positions and 0 for padding."""

    weights = valid_mask.unsqueeze(-1).type_as(tokens)
    return (tokens * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)


def pad_nodes(
    nodes: torch.Tensor,
    batch_index: torch.Tensor,
    batch_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack concatenated node states to ``[batch, max_atoms, dim]``.

    The returned mask is True on padding positions, which is the convention
    used by ``key_padding_mask``.
    """

    if batch_index.numel() == 0:
        raise RuntimeError("Graph batch has no atoms")
    if batch_index.numel() > 1 and not torch.all(batch_index[1:] >= batch_index[:-1]):
        raise RuntimeError("batch_index must be grouped by molecule in increasing order")
    # bincount is not implemented on MPS, so the counts are computed on CPU.
    counts = torch.bincount(batch_index.detach().to("cpu"), minlength=batch_size)
    if int(counts.min()) < 1:
        raise RuntimeError("Every molecule in the batch needs at least one atom")
    max_atoms = int(counts.max())
    padded = nodes.new_zeros((batch_size, max_atoms, nodes.size(-1)))
    pad_mask = torch.ones(batch_size, max_atoms, dtype=torch.bool, device=nodes.device)
    start = 0
    for graph_id in range(batch_size):
        count = int(counts[graph_id])
        padded[graph_id, :count] = nodes[start : start + count]
        pad_mask[graph_id, :count] = False
        start += count
    return padded, pad_mask
