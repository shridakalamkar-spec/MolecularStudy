"""Checkpoint evaluation on the saved scaffold test partition."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from amflm.config import config_from_dict
from amflm.data import (
    Collator,
    FingerprintScaler,
    MoleculeDataset,
    batch_to_device,
    feature_dims,
    prepare_data,
)
from amflm.metrics import score_predictions
from amflm.models.amflm import build_model
from amflm.models.smiles import SmilesFeaturizer

logger = logging.getLogger("amflm")


def predict(model, loader: DataLoader, device: torch.device) -> dict:
    model.eval()
    logits_all = []
    targets = []
    masks = []
    alphas = []
    smiles: list[str] = []
    for batch in loader:
        smiles.extend(batch["smiles"])
        targets.append(batch["y"].numpy())
        masks.append(batch["y_mask"].numpy())
        moved = batch_to_device(batch, device)
        with torch.no_grad():
            logits, alpha = model(moved)
        logits_all.append(logits.detach().cpu().numpy())
        alphas.append(alpha.detach().cpu().numpy())
    return {
        "logits": np.concatenate(logits_all, axis=0),
        "y": np.concatenate(targets, axis=0),
        "mask": np.concatenate(masks, axis=0),
        "alpha": np.concatenate(alphas, axis=0),
        "smiles": smiles,
    }


def probabilities_from_logits(logits: np.ndarray, task_type: str) -> np.ndarray:
    if task_type == "regression":
        return logits
    clipped = np.clip(logits, -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def evaluate_loader(model, loader, device, task_type: str, task_names: list[str]) -> dict:
    raw = predict(model, loader, device)
    prediction = probabilities_from_logits(raw["logits"], task_type)
    metrics = score_predictions(raw["y"], prediction, raw["mask"], task_names, task_type)
    metrics["y"] = raw["y"]
    metrics["pred"] = prediction
    metrics["mask"] = raw["mask"]
    metrics["alpha"] = raw["alpha"]
    metrics["smiles"] = raw["smiles"]
    metrics["logits"] = raw["logits"]
    return metrics


def scalar_metrics(metrics: dict) -> dict:
    return {
        "primary_metric": metrics["primary_metric"],
        "primary": metrics["primary"],
        "higher_is_better": metrics["higher_is_better"],
        "per_task": metrics["per_task"],
        **(
            {"rmse": metrics["rmse"]}
            if "rmse" in metrics
            else {"roc_auc": metrics["roc_auc"]}
        ),
    }


def write_prediction_tables(
    directory: Path,
    metrics: dict,
    task_names: list[str],
    modality_names: list[str],
    prefix: str,
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, smiles in enumerate(metrics["smiles"]):
        row = {"smiles": smiles}
        for task_index, name in enumerate(task_names):
            observed = metrics["mask"][index, task_index] > 0.5
            row[f"y_{name}"] = float(metrics["y"][index, task_index]) if observed else None
            row[f"pred_{name}"] = float(metrics["pred"][index, task_index])
        rows.append(row)
    pd.DataFrame(rows).to_csv(directory / f"{prefix}_predictions.csv", index=False)
    weights = pd.DataFrame(metrics["alpha"], columns=[f"alpha_{name}" for name in modality_names])
    weights.insert(0, "smiles", metrics["smiles"])
    weights.to_csv(directory / f"{prefix}_modality_weights.csv", index=False)


def load_checkpoint(path: str | Path, device: torch.device):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    cfg = config_from_dict(checkpoint["config"])
    prepared = prepare_data(cfg)
    if prepared.smiles_hash != checkpoint["smiles_sha256"]:
        raise RuntimeError(
            "The filtered molecule list no longer matches the checkpoint. "
            f"checkpoint={checkpoint['smiles_sha256']} current={prepared.smiles_hash}"
        )
    prepared.scaler = FingerprintScaler(
        mean=np.asarray(checkpoint["scaler_mean"], dtype=np.float32),
        scale=np.asarray(checkpoint["scaler_scale"], dtype=np.float32),
    )
    featurizer = SmilesFeaturizer(cfg.model)
    featurizer.load_state_dict(checkpoint.get("tokenizer"))
    atom_dim, bond_dim = feature_dims()
    model = build_model(
        cfg,
        n_tasks=len(checkpoint["task_names"]),
        vocab_size=checkpoint.get("vocab_size"),
        atom_dim=atom_dim,
        bond_dim=bond_dim,
    )
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    model.eval()
    return checkpoint, cfg, prepared, featurizer, model


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Evaluate a saved AMFLM checkpoint on its test split")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=None)
    args = parser.parse_args(argv)
    from amflm.train import resolve_device

    device = resolve_device(args.device)
    checkpoint, cfg, prepared, featurizer, model = load_checkpoint(args.checkpoint, device)
    batch_size = args.batch_size or cfg.train.batch_size
    dataset = MoleculeDataset(prepared.records, checkpoint["test_idx"], prepared.scaler)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=Collator(featurizer, cfg.model),
    )
    metrics = evaluate_loader(model, loader, device, prepared.task_type, checkpoint["task_names"])
    summary = scalar_metrics(metrics)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
