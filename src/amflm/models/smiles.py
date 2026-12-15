"""SMILES tokenizers and transformer encoders.

ChemBERTa uses the checkpoint tokenizer and returns every token state.
The tiny encoder is a from-scratch Transformer for smoke tests and the demo.
It is not the encoder behind a manuscript table.
"""

from __future__ import annotations

import re

import torch
from torch import nn

from amflm.config import ModelConfig

SMILES_PATTERN = re.compile(
    r"(\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\|\/|:|~|@|\?|>|\*|\$|%[0-9]{2}|[0-9])"
)


class TinySmilesTokenizer:
    """Regex SMILES tokenizer with a vocabulary fit on the training split only."""

    def __init__(self) -> None:
        self.pad_token = "<pad>"
        self.unk_token = "<unk>"
        self.bos_token = "<s>"
        self.eos_token = "</s>"
        self.token_to_id: dict[str, int] = {
            self.pad_token: 0,
            self.unk_token: 1,
            self.bos_token: 2,
            self.eos_token: 3,
        }

    @property
    def vocab_size(self) -> int:
        return len(self.token_to_id)

    def tokenize(self, smiles: str) -> list[str]:
        return SMILES_PATTERN.findall(smiles)

    def fit(self, smiles_list: list[str]) -> None:
        for smiles in smiles_list:
            for token in self.tokenize(smiles):
                if token not in self.token_to_id:
                    self.token_to_id[token] = len(self.token_to_id)

    def encode(self, smiles: str, max_length: int) -> tuple[list[int], list[int]]:
        tokens = [self.bos_token, *self.tokenize(smiles), self.eos_token]
        ids = [self.token_to_id.get(token, 1) for token in tokens][:max_length]
        return ids, [1] * len(ids)

    def state_dict(self) -> dict:
        return {"token_to_id": dict(self.token_to_id)}

    def load_state_dict(self, state: dict) -> None:
        self.token_to_id = {str(token): int(index) for token, index in state["token_to_id"].items()}


class SmilesFeaturizer:
    def __init__(self, model_cfg: ModelConfig) -> None:
        self.kind = model_cfg.smiles_encoder
        self.max_length = model_cfg.max_smiles_length
        self.checkpoint = model_cfg.chemberta_checkpoint
        if self.kind == "tiny":
            self.tokenizer: TinySmilesTokenizer | object = TinySmilesTokenizer()
            self.vocab_size: int | None = None
            self.pool = "mean"
        elif self.kind == "chemberta":
            self.tokenizer = _load_chemberta_tokenizer(self.checkpoint)
            self.vocab_size = int(len(self.tokenizer))
            self.pool = "cls"
        else:
            raise ValueError(f"Unknown SMILES encoder '{self.kind}'")

    def fit(self, smiles_list: list[str]) -> None:
        if self.kind == "tiny":
            assert isinstance(self.tokenizer, TinySmilesTokenizer)
            self.tokenizer.fit(smiles_list)
            self.vocab_size = self.tokenizer.vocab_size

    def state_dict(self) -> dict | None:
        if self.kind == "tiny":
            assert isinstance(self.tokenizer, TinySmilesTokenizer)
            return self.tokenizer.state_dict()
        return None

    def load_state_dict(self, state: dict | None) -> None:
        if self.kind != "tiny":
            return
        if state is None:
            raise ValueError("Tiny SMILES encoder checkpoint is missing its tokenizer")
        assert isinstance(self.tokenizer, TinySmilesTokenizer)
        self.tokenizer.load_state_dict(state)
        self.vocab_size = self.tokenizer.vocab_size

    def encode_batch(self, smiles: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        if self.kind == "chemberta":
            encoded = self.tokenizer(
                smiles,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            return encoded["input_ids"].long(), encoded["attention_mask"].long()
        assert isinstance(self.tokenizer, TinySmilesTokenizer)
        encoded_rows = [self.tokenizer.encode(item, self.max_length) for item in smiles]
        width = max(len(ids) for ids, _ in encoded_rows)
        ids = torch.zeros((len(smiles), width), dtype=torch.long)
        mask = torch.zeros((len(smiles), width), dtype=torch.long)
        for row, (token_ids, token_mask) in enumerate(encoded_rows):
            length = len(token_ids)
            ids[row, :length] = torch.tensor(token_ids, dtype=torch.long)
            mask[row, :length] = torch.tensor(token_mask, dtype=torch.long)
        return ids, mask


def _load_chemberta_tokenizer(checkpoint: str):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(checkpoint)


class TinySmilesEncoder(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        hidden: int,
        n_layers: int,
        n_heads: int,
        max_length: int,
        dropout: float,
        pad_id: int = 0,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden
        self.embedding = nn.Embedding(vocab_size, hidden, padding_idx=pad_id)
        self.position = nn.Embedding(max_length, hidden)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=n_heads,
            dim_feedforward=hidden * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer,
            num_layers=n_layers,
            enable_nested_tensor=False,
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        batch, length = input_ids.shape
        positions = torch.arange(length, device=input_ids.device).unsqueeze(0).expand(batch, length)
        hidden = self.embedding(input_ids) + self.position(positions)
        padding = attention_mask == 0
        hidden = self.encoder(hidden, src_key_padding_mask=padding)
        return hidden.masked_fill(padding.unsqueeze(-1), 0.0)


class ChemBERTaEncoder(nn.Module):
    """RoBERTa body of DeepChem/ChemBERTa-77M-MLM, fine-tuned unless frozen."""

    def __init__(self, checkpoint: str, freeze: bool = False) -> None:
        super().__init__()
        self.backbone = _load_chemberta_backbone(checkpoint)
        self.hidden_size = int(self.backbone.config.hidden_size)
        self.freeze = freeze
        if freeze:
            for parameter in self.backbone.parameters():
                parameter.requires_grad = False

    def train(self, mode: bool = True) -> "ChemBERTaEncoder":
        super().train(mode)
        if self.freeze:
            self.backbone.eval()
        return self

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        output = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        return output.last_hidden_state


def _load_chemberta_backbone(checkpoint: str) -> nn.Module:
    """Load the RoBERTa body. The masked-LM head and the pooler are not used."""

    from transformers import AutoModel, AutoModelForMaskedLM

    try:
        return AutoModel.from_pretrained(checkpoint, add_pooling_layer=False)
    except Exception:
        masked = AutoModelForMaskedLM.from_pretrained(checkpoint)
        backbone = masked.roberta if hasattr(masked, "roberta") else masked.base_model
        if hasattr(backbone, "pooler"):
            backbone.pooler = None
        return backbone
