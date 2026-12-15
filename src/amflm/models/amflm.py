"""Full AMFLM network.

Final representation, manuscript Eq. (8), then the prediction MLP, Eq. (9):

    h_final = h_fusion + h_cross
    y = MLP(h_final)

``h_cross`` is zero when cross-modal attention is ablated. A single-modality
ablation uses that modality's projected vector as ``h_final``. Removing
adaptive fusion keeps every active modality and replaces the gate with equal
weights, so the prediction head still receives a vector of the fusion width.
"""

from __future__ import annotations

import torch
from torch import nn

from amflm.config import Config, ModelConfig
from amflm.models.descriptor import DescriptorEncoder
from amflm.models.fusion import (
    AdaptiveGate,
    CrossModalAttention,
    Projection,
    masked_mean,
    pad_nodes,
)
from amflm.models.graph import BondMPNN
from amflm.models.smiles import ChemBERTaEncoder, TinySmilesEncoder


class AMFLM(nn.Module):
    def __init__(
        self,
        *,
        n_tasks: int,
        atom_dim: int,
        bond_dim: int,
        fingerprint_dim: int,
        vocab_size: int | None,
        model_cfg: ModelConfig,
    ) -> None:
        super().__init__()
        self.model_cfg = model_cfg
        self.use_smiles = model_cfg.use_smiles
        self.use_graph = model_cfg.use_graph
        self.use_descriptor = model_cfg.use_descriptor
        self.use_adaptive_fusion = model_cfg.use_adaptive_fusion
        self.use_cross_attention = model_cfg.use_cross_attention
        self.pool = "cls" if model_cfg.smiles_encoder == "chemberta" else "mean"
        self.modality_names: list[str] = []

        if self.use_smiles:
            if model_cfg.smiles_encoder == "chemberta":
                self.smiles_encoder = ChemBERTaEncoder(
                    model_cfg.chemberta_checkpoint,
                    freeze=model_cfg.freeze_smiles_encoder,
                )
                smiles_dim = self.smiles_encoder.hidden_size
            elif model_cfg.smiles_encoder == "tiny":
                if vocab_size is None:
                    raise ValueError("The tiny SMILES encoder needs a fitted vocabulary size")
                self.smiles_encoder = TinySmilesEncoder(
                    vocab_size=vocab_size,
                    hidden=model_cfg.tiny_hidden,
                    n_layers=model_cfg.tiny_layers,
                    n_heads=model_cfg.tiny_heads,
                    max_length=model_cfg.max_smiles_length,
                    dropout=model_cfg.dropout,
                )
                smiles_dim = model_cfg.tiny_hidden
            else:
                raise ValueError(f"Unknown SMILES encoder '{model_cfg.smiles_encoder}'")
            self.proj_smiles = Projection(smiles_dim, model_cfg.fusion_dim)
            self.modality_names.append("smiles")

        if self.use_graph:
            self.graph_encoder = BondMPNN(
                atom_dim=atom_dim,
                bond_dim=bond_dim,
                hidden=model_cfg.gnn_hidden,
                n_layers=model_cfg.gnn_layers,
                dropout=model_cfg.dropout,
            )
            self.proj_graph = Projection(model_cfg.gnn_hidden, model_cfg.fusion_dim)
            self.modality_names.append("graph")

        if self.use_descriptor:
            self.descriptor_encoder = DescriptorEncoder(
                fingerprint_dim,
                model_cfg.descriptor_hidden,
                model_cfg.dropout,
            )
            self.proj_descriptor = Projection(model_cfg.descriptor_hidden, model_cfg.fusion_dim)
            self.modality_names.append("descriptor")

        n_modalities = len(self.modality_names)
        if n_modalities > 1 and self.use_adaptive_fusion:
            self.gate = AdaptiveGate(model_cfg.fusion_dim, n_modalities, hidden=model_cfg.fusion_dim)
        else:
            self.gate = None

        if self.use_cross_attention:
            self.cross_attention = CrossModalAttention(
                model_cfg.fusion_dim,
                model_cfg.cross_attention_heads,
                model_cfg.dropout,
            )
        else:
            self.cross_attention = None

        self.head = nn.Sequential(
            nn.Linear(model_cfg.fusion_dim, model_cfg.fusion_dim),
            nn.GELU(),
            nn.Dropout(model_cfg.dropout),
            nn.Linear(model_cfg.fusion_dim, n_tasks),
        )

    def forward(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        modalities: list[torch.Tensor] = []
        smiles_tokens = None
        smiles_pad = None
        atom_states = None
        atom_pad = None
        batch_size = _batch_size(batch)

        if self.use_smiles:
            tokens = self.smiles_encoder(batch["input_ids"], batch["attention_mask"])
            tokens = self.proj_smiles(tokens)
            if self.pool == "cls":
                pooled = tokens[:, 0]
            else:
                pooled = masked_mean(tokens, batch["attention_mask"])
            smiles_tokens = tokens
            smiles_pad = batch["attention_mask"] == 0
            modalities.append(pooled)

        if self.use_graph:
            nodes = self.graph_encoder(batch["x"], batch["edge_index"], batch["edge_attr"])
            nodes = self.proj_graph(nodes)
            atom_states, atom_pad = pad_nodes(nodes, batch["batch_index"], batch_size)
            modalities.append(masked_mean(atom_states, (~atom_pad).type_as(atom_states)))

        if self.use_descriptor:
            modalities.append(self.proj_descriptor(self.descriptor_encoder(batch["fingerprint"])))

        if self.gate is None:
            weight = 1.0 / len(modalities)
            alpha = modalities[0].new_full((batch_size, len(modalities)), weight)
        else:
            alpha = self.gate(modalities)

        fused = modalities[0] * alpha[:, 0:1]
        for index in range(1, len(modalities)):
            fused = fused + modalities[index] * alpha[:, index : index + 1]

        if self.cross_attention is not None:
            assert smiles_tokens is not None and smiles_pad is not None
            assert atom_states is not None and atom_pad is not None
            fused = fused + self.cross_attention(smiles_tokens, smiles_pad, atom_states, atom_pad)

        return self.head(fused), alpha


def build_model(
    cfg: Config,
    *,
    n_tasks: int,
    vocab_size: int | None,
    atom_dim: int,
    bond_dim: int,
) -> AMFLM:
    assert cfg.model is not None
    return AMFLM(
        n_tasks=n_tasks,
        atom_dim=atom_dim,
        bond_dim=bond_dim,
        fingerprint_dim=cfg.model.fingerprint_bits,
        vocab_size=vocab_size,
        model_cfg=cfg.model,
    )


def _batch_size(batch: dict) -> int:
    if "input_ids" in batch:
        return int(batch["input_ids"].size(0))
    if "fingerprint" in batch:
        return int(batch["fingerprint"].size(0))
    return int(batch["batch_index"].max().item()) + 1
