"""MoleculeNet loading, featurization, and batching."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem import Crippen
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset

from amflm.config import Config
from amflm.features import (
    ATOM_FEATURE_DIM,
    BOND_FEATURE_DIM,
    featurize_molecule,
)
from amflm.models.smiles import SmilesFeaturizer
from amflm.splits import bemis_murcko_split, require_nonempty

logger = logging.getLogger("amflm")

DEMO_SMILES: tuple[str, ...] = (
    "c1ccccc1",
    "C1CCCCC1",
    "C1CCCC1",
    "C1CCC1",
    "C1CC1",
    "c1ccncc1",
    "c1ccoc1",
    "c1ccsc1",
    "c1c[nH]cc1",
    "c1cncnc1",
    "c1cnccn1",
    "c1ccnnc1",
    "c1ccc2ccccc2c1",
    "c1ccc2ncccc2c1",
    "c1ccc2cnccc2c1",
    "C1CCOCC1",
    "C1CCNCC1",
    "C1COCCN1",
    "C1CCOC1",
    "C1CCNC1",
    "c1ccc2[nH]ccc2c1",
    "c1ncc[nH]1",
    "c1cocn1",
    "c1cscn1",
    "c1ccc2occc2c1",
    "c1ccc2sccc2c1",
    "C1CCCCCCC1",
    "C1CCCOCC1",
    "c1cnc2ccccc2n1",
    "c1ccc2c(c1)ccc1ccccc12",
    "c1ccc2cc3ccccc3cc2c1",
    "C1CCSCC1",
)


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    task_type: str
    smiles_column: str
    task_columns: tuple[str, ...]
    url: str | None = None
    filename: str | None = None


SPECS: dict[str, DatasetSpec] = {
    "esol": DatasetSpec(
        name="esol",
        task_type="regression",
        smiles_column="smiles",
        task_columns=("measured log solubility in mols per litre",),
        url="https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/delaney-processed.csv",
        filename="delaney-processed.csv",
    ),
    "freesolv": DatasetSpec(
        name="freesolv",
        task_type="regression",
        smiles_column="smiles",
        task_columns=("expt",),
        url="https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/SAMPL.csv",
        filename="SAMPL.csv",
    ),
    "bbbp": DatasetSpec(
        name="bbbp",
        task_type="classification",
        smiles_column="smiles",
        task_columns=("p_np",),
        url="https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/BBBP.csv",
        filename="BBBP.csv",
    ),
    "clintox": DatasetSpec(
        name="clintox",
        task_type="classification",
        smiles_column="smiles",
        task_columns=("FDA_APPROVED", "CT_TOX"),
        url="https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/clintox.csv.gz",
        filename="clintox.csv.gz",
    ),
    "demo": DatasetSpec(
        name="demo",
        task_type="regression",
        smiles_column="smiles",
        task_columns=("logp",),
    ),
}


@dataclass
class MoleculeRecord:
    smiles: str
    y: np.ndarray
    y_mask: np.ndarray
    x: np.ndarray
    edge_index: np.ndarray
    edge_attr: np.ndarray
    fingerprint: np.ndarray
    scaffold: str


@dataclass
class FingerprintScaler:
    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, fingerprints: np.ndarray) -> "FingerprintScaler":
        scaler = StandardScaler()
        scaler.fit(fingerprints)
        scale = scaler.scale_.astype(np.float32).copy()
        scale[scale == 0] = 1.0
        return cls(mean=scaler.mean_.astype(np.float32), scale=scale)

    def transform(self, fingerprint: np.ndarray) -> np.ndarray:
        return ((fingerprint - self.mean) / self.scale).astype(np.float32)

    def transform_matrix(self, fingerprints: np.ndarray) -> np.ndarray:
        return ((fingerprints - self.mean) / self.scale).astype(np.float32)


@dataclass
class PreparedData:
    records: list[MoleculeRecord]
    split: dict
    scaler: FingerprintScaler
    task_names: list[str]
    task_type: str
    smiles_hash: str
    dropped: list[tuple[str, str]]
    raw_count: int


class MoleculeDataset(Dataset):
    def __init__(
        self,
        records: Sequence[MoleculeRecord],
        indices: Sequence[int],
        scaler: FingerprintScaler,
    ) -> None:
        self.records = list(records)
        self.indices = [int(index) for index in indices]
        self.scaler = scaler

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> dict:
        record = self.records[self.indices[index]]
        return {
            "smiles": record.smiles,
            "y": record.y,
            "y_mask": record.y_mask,
            "x": record.x,
            "edge_index": record.edge_index,
            "edge_attr": record.edge_attr,
            "fingerprint": self.scaler.transform(record.fingerprint),
        }


class Collator:
    def __init__(self, featurizer: SmilesFeaturizer, model_cfg) -> None:
        self.featurizer = featurizer
        self.use_smiles = model_cfg.use_smiles
        self.use_graph = model_cfg.use_graph
        self.use_descriptor = model_cfg.use_descriptor

    def __call__(self, samples: list[dict]) -> dict:
        batch: dict = {
            "smiles": [sample["smiles"] for sample in samples],
            "y": torch.tensor(np.stack([sample["y"] for sample in samples]), dtype=torch.float32),
            "y_mask": torch.tensor(
                np.stack([sample["y_mask"] for sample in samples]),
                dtype=torch.float32,
            ),
        }
        if self.use_smiles:
            input_ids, attention_mask = self.featurizer.encode_batch(batch["smiles"])
            batch["input_ids"] = input_ids
            batch["attention_mask"] = attention_mask
        if self.use_graph:
            batch.update(_pack_graphs(samples))
        if self.use_descriptor:
            batch["fingerprint"] = torch.tensor(
                np.stack([sample["fingerprint"] for sample in samples]),
                dtype=torch.float32,
            )
        return batch


def batch_to_device(batch: dict, device: torch.device) -> dict:
    moved = {}
    for key, value in batch.items():
        moved[key] = value.to(device) if torch.is_tensor(value) else value
    return moved


def get_spec(name: str) -> DatasetSpec:
    if name not in SPECS:
        known = ", ".join(sorted(SPECS))
        raise KeyError(f"Unknown dataset '{name}'. Choose from: {known}")
    return SPECS[name]


def resolve_tasks(spec: DatasetSpec, requested: list[str] | None) -> list[str]:
    if requested is None:
        return list(spec.task_columns)
    missing = [task for task in requested if task not in spec.task_columns]
    if missing:
        raise ValueError(
            f"Unknown tasks {missing} for {spec.name}. Available: {list(spec.task_columns)}"
        )
    return list(requested)


def demo_table() -> pd.DataFrame:
    rows = []
    for smiles in DEMO_SMILES:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise RuntimeError(f"Demo SMILES failed to parse: {smiles}")
        rows.append({"smiles": smiles, "logp": float(Crippen.MolLogP(mol))})
    return pd.DataFrame(rows)


def smiles_hash(smiles: Sequence[str]) -> str:
    digest = hashlib.sha256()
    for item in smiles:
        digest.update(item.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def prepare_data(cfg: Config, frame: pd.DataFrame | None = None) -> PreparedData:
    assert cfg.model is not None and cfg.split is not None
    spec = get_spec(cfg.dataset)
    task_names = resolve_tasks(spec, cfg.tasks)
    table = demo_table() if spec.name == "demo" and frame is None else frame
    if table is None:
        table = load_table(spec, Path(cfg.data_dir))
    raw_count = int(len(table))
    records: list[MoleculeRecord] = []
    dropped: list[tuple[str, str]] = []
    for _, row in table.iterrows():
        smiles = str(row[spec.smiles_column]) if spec.smiles_column in row else str(row["smiles"])
        values = []
        for task in task_names:
            values.append(pd.to_numeric(row[task], errors="coerce"))
        target = np.asarray(values, dtype=np.float32)
        if np.isnan(target).all():
            dropped.append((smiles, "missing_labels"))
            continue
        graph, reason = featurize_molecule(
            smiles,
            radius=cfg.model.fingerprint_radius,
            n_bits=cfg.model.fingerprint_bits,
            fingerprint_chirality=cfg.model.fingerprint_chirality,
            scaffold_chirality=cfg.split.include_chirality,
        )
        if graph is None:
            dropped.append((smiles, reason or "unparsable"))
            continue
        mask = (~np.isnan(target)).astype(np.float32)
        records.append(
            MoleculeRecord(
                smiles=smiles,
                y=np.nan_to_num(target, nan=0.0).astype(np.float32),
                y_mask=mask,
                x=graph.x,
                edge_index=graph.edge_index,
                edge_attr=graph.edge_attr,
                fingerprint=graph.fingerprint,
                scaffold=graph.scaffold,
            )
        )
    if len(records) < 3:
        raise RuntimeError(f"{spec.name} produced only {len(records)} featurized molecules")
    split = bemis_murcko_split(
        [record.smiles for record in records],
        scaffolds=[record.scaffold for record in records],
        frac_train=cfg.split.frac_train,
        frac_valid=cfg.split.frac_valid,
        frac_test=cfg.split.frac_test,
        include_chirality=cfg.split.include_chirality,
    )
    require_nonempty(split)
    train_fps = np.stack([records[index].fingerprint for index in split["train"]])
    scaler = FingerprintScaler.fit(train_fps)
    digest = smiles_hash([record.smiles for record in records])
    logger.info(
        "Kept %d / %d molecules for %s; dropped %d",
        len(records),
        raw_count,
        spec.name,
        len(dropped),
    )
    logger.info(
        "Scaffold split train=%d valid=%d test=%d scaffolds=%d",
        len(split["train"]),
        len(split["valid"]),
        len(split["test"]),
        split["n_scaffolds"],
    )
    return PreparedData(
        records=records,
        split=split,
        scaler=scaler,
        task_names=task_names,
        task_type=spec.task_type,
        smiles_hash=digest,
        dropped=dropped,
        raw_count=raw_count,
    )


def load_table(spec: DatasetSpec, data_dir: Path) -> pd.DataFrame:
    if spec.url is None or spec.filename is None:
        raise ValueError(f"{spec.name} has no remote table")
    path = _download(spec.url, data_dir / "raw" / spec.filename)
    frame = pd.read_csv(path)
    if spec.smiles_column not in frame.columns:
        raise KeyError(
            f"{spec.filename} has no '{spec.smiles_column}' column. Found: {list(frame.columns)}"
        )
    missing = [column for column in spec.task_columns if column not in frame.columns]
    if missing:
        raise KeyError(f"{spec.filename} is missing {missing}. Found: {list(frame.columns)}")
    table = pd.DataFrame({spec.smiles_column: frame[spec.smiles_column].astype(str)})
    for column in spec.task_columns:
        table[column] = pd.to_numeric(frame[column], errors="coerce")
    return table.reset_index(drop=True)


def split_manifest(prepared: PreparedData, cfg: Config) -> dict:
    import rdkit

    split = prepared.split
    return {
        "dataset": cfg.dataset,
        "algorithm": "bemis-murcko-deepchem-greedy",
        "empty_scaffold_policy": "shared_empty_string",
        "include_chirality": cfg.split.include_chirality,
        "fractions": {
            "train": cfg.split.frac_train,
            "valid": cfg.split.frac_valid,
            "test": cfg.split.frac_test,
        },
        "raw_count": prepared.raw_count,
        "n_molecules": len(prepared.records),
        "n_dropped": len(prepared.dropped),
        "n_scaffolds": split["n_scaffolds"],
        "sizes": {
            "train": len(split["train"]),
            "valid": len(split["valid"]),
            "test": len(split["test"]),
        },
        "train_idx": split["train"],
        "valid_idx": split["valid"],
        "test_idx": split["test"],
        "smiles_sha256": prepared.smiles_hash,
        "source_sha256": hashlib.sha256((Path(cfg.data_dir) / "raw" / SPECS[cfg.dataset].filename).read_bytes()).hexdigest() if SPECS[cfg.dataset].filename and (Path(cfg.data_dir) / "raw" / SPECS[cfg.dataset].filename).exists() else None,
        "rdkit_version": getattr(rdkit, "__version__", None),
        "note": (
            "Indices refer to the filtered table of molecules RDKit could "
            "featurize, in source-file order. The same indices are reused "
            "for every seed, ablation, and baseline."
        ),
    }


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonify(payload), indent=2) + "\n")


def _jsonify(value):
    if isinstance(value, dict):
        return {str(key): _jsonify(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonify(item) for item in value]
    if isinstance(value, np.ndarray):
        return _jsonify(value.tolist())
    if isinstance(value, np.floating):
        value = float(value)
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return value
    if isinstance(value, np.integer):
        return int(value)
    return value


def _download(url: str, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        return destination
    temporary = destination.with_suffix(destination.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "amflm/0.1"})
    logger.info("Downloading %s", url)
    try:
        with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as handle:
            handle.write(response.read())
    except Exception as exc:
        if temporary.exists():
            temporary.unlink()
        raise RuntimeError(f"Failed to download {url}") from exc
    temporary.replace(destination)
    return destination


def _pack_graphs(samples: list[dict]) -> dict[str, torch.Tensor]:
    xs = []
    batch_index = []
    edge_indices = []
    edge_attrs = []
    offset = 0
    for graph_id, sample in enumerate(samples):
        x = sample["x"]
        n_atoms = x.shape[0]
        xs.append(x)
        batch_index.append(np.full(n_atoms, graph_id, dtype=np.int64))
        edge_index = sample["edge_index"]
        if edge_index.shape[1] > 0:
            edge_indices.append(edge_index + offset)
            edge_attrs.append(sample["edge_attr"])
        offset += n_atoms
    if edge_indices:
        packed_edges = np.concatenate(edge_indices, axis=1)
        packed_attr = np.concatenate(edge_attrs, axis=0)
    else:
        packed_edges = np.zeros((2, 0), dtype=np.int64)
        packed_attr = np.zeros((0, BOND_FEATURE_DIM), dtype=np.float32)
    return {
        "x": torch.tensor(np.concatenate(xs, axis=0), dtype=torch.float32),
        "edge_index": torch.tensor(packed_edges, dtype=torch.long),
        "edge_attr": torch.tensor(packed_attr, dtype=torch.float32),
        "batch_index": torch.tensor(np.concatenate(batch_index), dtype=torch.long),
    }


def feature_dims() -> tuple[int, int]:
    return ATOM_FEATURE_DIM, BOND_FEATURE_DIM
