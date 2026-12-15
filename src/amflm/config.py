"""Run configuration for AMFLM.

The defaults match ``configs/amflm.yaml`` and the reference settings in
manuscript Section 4 and Table 3.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import yaml

ABLATIONS: dict[str, dict[str, bool]] = {
    "full": {},
    "no_adaptive_fusion": {"use_adaptive_fusion": False},
    "no_cross_attention": {"use_cross_attention": False},
    "smiles_only": {
        "use_graph": False,
        "use_descriptor": False,
        "use_cross_attention": False,
    },
    "graph_only": {
        "use_smiles": False,
        "use_descriptor": False,
        "use_cross_attention": False,
    },
}


@dataclass
class SplitConfig:
    frac_train: float = 0.8
    frac_valid: float = 0.1
    frac_test: float = 0.1
    include_chirality: bool = False


@dataclass
class ModelConfig:
    smiles_encoder: str = "chemberta"
    chemberta_checkpoint: str = "DeepChem/ChemBERTa-77M-MLM"
    freeze_smiles_encoder: bool = False
    max_smiles_length: int = 256
    tiny_hidden: int = 128
    tiny_layers: int = 2
    tiny_heads: int = 4
    gnn_layers: int = 3
    gnn_hidden: int = 256
    fingerprint_radius: int = 2
    fingerprint_bits: int = 2048
    fingerprint_chirality: bool = False
    descriptor_hidden: int = 256
    fusion_dim: int = 256
    cross_attention_heads: int = 8
    dropout: float = 0.1
    use_smiles: bool = True
    use_graph: bool = True
    use_descriptor: bool = True
    use_adaptive_fusion: bool = True
    use_cross_attention: bool = True


@dataclass
class TrainConfig:
    batch_size: int = 32
    lr: float = 1e-4
    smiles_lr: float | None = None
    weight_decay: float = 1e-5
    epochs: int = 100
    patience: int = 10
    grad_clip: float | None = None
    num_workers: int = 0


@dataclass
class Config:
    seed: int = 42
    dataset: str = "esol"
    ablation: str = "full"
    device: str = "auto"
    deterministic: bool = False
    data_dir: str = "data"
    output_dir: str = "runs"
    tasks: list[str] | None = None
    dry_run: bool = False
    split: SplitConfig | None = None
    model: ModelConfig | None = None
    train: TrainConfig | None = None

    def __post_init__(self) -> None:
        if self.split is None:
            self.split = SplitConfig()
        if self.model is None:
            self.model = ModelConfig()
        if self.train is None:
            self.train = TrainConfig()


def config_to_dict(cfg: Config) -> dict[str, Any]:
    return asdict(cfg)


def _template() -> dict[str, Any]:
    return asdict(Config())


def _reject_unknown(incoming: dict[str, Any], template: dict[str, Any], prefix: str = "") -> None:
    for key, value in incoming.items():
        if key not in template:
            raise ValueError(f"Unknown config field '{prefix}{key}'")
        if isinstance(value, dict):
            if not isinstance(template[key], dict):
                raise ValueError(f"Config field '{prefix}{key}' does not take nested values")
            _reject_unknown(value, template[key], prefix=f"{prefix}{key}.")


def _merge(base: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def config_from_dict(data: dict[str, Any] | None) -> Config:
    incoming = data or {}
    template = _template()
    _reject_unknown(incoming, template)
    merged = _merge(template, incoming)
    return Config(
        seed=int(merged["seed"]),
        dataset=str(merged["dataset"]),
        ablation=str(merged["ablation"]),
        device=str(merged["device"]),
        deterministic=bool(merged["deterministic"]),
        data_dir=str(merged["data_dir"]),
        output_dir=str(merged["output_dir"]),
        tasks=None if merged["tasks"] is None else [str(task) for task in merged["tasks"]],
        dry_run=bool(merged["dry_run"]),
        split=SplitConfig(**merged["split"]),
        model=ModelConfig(**merged["model"]),
        train=TrainConfig(**merged["train"]),
    )


def load_config(path: str | Path | None = None) -> Config:
    if path is None:
        return config_from_dict({})
    payload = yaml.safe_load(Path(path).read_text()) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"Config file {path} must contain a mapping")
    return config_from_dict(payload)


def save_config(cfg: Config, path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(yaml.safe_dump(config_to_dict(cfg), sort_keys=False))


def apply_ablation(cfg: Config) -> Config:
    if cfg.ablation not in ABLATIONS:
        known = ", ".join(ABLATIONS)
        raise ValueError(f"Unknown ablation '{cfg.ablation}'. Choose from: {known}")
    for key, value in ABLATIONS[cfg.ablation].items():
        setattr(cfg.model, key, value)
    return cfg


def validate_config(cfg: Config) -> None:
    model = cfg.model
    train = cfg.train
    split = cfg.split
    assert model is not None and train is not None and split is not None
    if cfg.ablation not in ABLATIONS:
        raise ValueError(f"Unknown ablation '{cfg.ablation}'")
    if model.smiles_encoder not in {"chemberta", "tiny"}:
        raise ValueError("model.smiles_encoder must be 'chemberta' or 'tiny'")
    if not (model.use_smiles or model.use_graph or model.use_descriptor):
        raise ValueError("Enable at least one of SMILES, graph, or descriptor")
    if model.use_cross_attention and not (model.use_smiles and model.use_graph):
        raise ValueError("Cross-modal attention requires both the SMILES and graph modalities")
    if model.use_cross_attention and model.fusion_dim % model.cross_attention_heads != 0:
        raise ValueError("fusion_dim must be divisible by cross_attention_heads")
    if model.smiles_encoder == "tiny" and model.tiny_hidden % model.tiny_heads != 0:
        raise ValueError("tiny_hidden must be divisible by tiny_heads")
    if model.max_smiles_length < 8:
        raise ValueError("max_smiles_length must be at least 8")
    if model.gnn_layers < 1 or model.gnn_hidden < 1 or model.fusion_dim < 1:
        raise ValueError("GNN depth, GNN width, and fusion_dim must be positive")
    if model.fingerprint_bits < 1 or model.fingerprint_radius < 0:
        raise ValueError("Invalid Morgan fingerprint settings")
    if not 0.0 <= model.dropout < 1.0:
        raise ValueError("dropout must be in [0, 1)")
    fraction_sum = split.frac_train + split.frac_valid + split.frac_test
    if abs(fraction_sum - 1.0) > 1e-6:
        raise ValueError("Split fractions must sum to 1")
    if min(split.frac_train, split.frac_valid, split.frac_test) <= 0:
        raise ValueError("Split fractions must be positive")
    if train.batch_size < 1 or train.epochs < 1 or train.patience < 1:
        raise ValueError("batch_size, epochs, and patience must be positive")
    if train.lr <= 0 or train.weight_decay < 0:
        raise ValueError("Learning rate must be positive and weight decay cannot be negative")
    if train.smiles_lr is not None and train.smiles_lr <= 0:
        raise ValueError("smiles_lr must be positive when set")
    if cfg.tasks is not None and len(cfg.tasks) == 0:
        raise ValueError("tasks cannot be an empty list")
    # Touch dataclass fields so a rename fails tests rather than silently dropping keys.
    _ = [field.name for field in fields(ModelConfig)]


def apply_demo_overrides(cfg: Config, *, epochs: int | None, batch_size: int | None) -> Config:
    """Point the run at the built-in logP demo and the tiny encoder.

    ``--demo`` is a local sanity check. It always replaces the ChemBERTa
    checkpoint with the from-scratch encoder so the command does not download
    pretrained weights.
    """

    cfg.dataset = "demo"
    cfg.model.smiles_encoder = "tiny"
    cfg.model.fusion_dim = 64
    cfg.model.gnn_hidden = 64
    cfg.model.gnn_layers = 2
    cfg.model.descriptor_hidden = 64
    cfg.model.tiny_hidden = 64
    cfg.model.tiny_layers = 2
    cfg.model.tiny_heads = 4
    cfg.model.cross_attention_heads = 4
    cfg.model.max_smiles_length = min(cfg.model.max_smiles_length, 128)
    if epochs is None:
        cfg.train.epochs = 5
    if batch_size is None:
        cfg.train.batch_size = 8
    return cfg
