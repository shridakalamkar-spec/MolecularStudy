"""End-to-end AMFLM training on one scaffold split and one seed."""

from __future__ import annotations

import argparse
import copy
import json
import logging
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from amflm.config import (
    apply_ablation,
    apply_demo_overrides,
    load_config,
    save_config,
    validate_config,
)
from amflm.data import (
    Collator,
    MoleculeDataset,
    batch_to_device,
    feature_dims,
    prepare_data,
    split_manifest,
    write_json,
)
from amflm.environment import capture_environment
from amflm.evaluate import evaluate_loader, scalar_metrics, write_prediction_tables
from amflm.metrics import is_improved, task_loss
from amflm.models.amflm import build_model
from amflm.models.smiles import SmilesFeaturizer

logger = logging.getLogger("amflm")


def set_seed(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


def run_directory(cfg) -> Path:
    path = Path(cfg.output_dir) / cfg.dataset / cfg.ablation / f"seed_{cfg.seed}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def run_training(cfg, frame=None) -> dict:
    apply_ablation(cfg)
    validate_config(cfg)
    set_seed(cfg.seed, deterministic=cfg.deterministic)
    device = resolve_device(cfg.device)
    run_dir = run_directory(cfg)
    environment = capture_environment()
    environment["device"] = str(device)
    environment["deterministic"] = cfg.deterministic
    write_json(run_dir / "environment.json", environment)
    save_config(cfg, run_dir / "resolved_config.yaml")

    prepared = prepare_data(cfg, frame)
    write_json(run_dir / "split.json", _json_split(split_manifest(prepared, cfg)))
    if prepared.dropped:
        dropped_path = run_dir / "dropped_smiles.txt"
        dropped_path.write_text(
            "\n".join(f"{reason}\t{smiles}" for smiles, reason in prepared.dropped) + "\n"
        )

    featurizer = SmilesFeaturizer(cfg.model)
    featurizer.fit([prepared.records[index].smiles for index in prepared.split["train"]])
    collator = Collator(featurizer, cfg.model)
    loaders = {
        part: DataLoader(
            MoleculeDataset(prepared.records, prepared.split[part], prepared.scaler),
            batch_size=cfg.train.batch_size,
            shuffle=(part == "train"),
            num_workers=cfg.train.num_workers,
            generator=_generator(cfg.seed) if part == "train" else None,
            collate_fn=collator,
        )
        for part in ("train", "valid", "test")
    }
    atom_dim, bond_dim = feature_dims()
    model = build_model(
        cfg,
        n_tasks=len(prepared.task_names),
        vocab_size=featurizer.vocab_size,
        atom_dim=atom_dim,
        bond_dim=bond_dim,
    ).to(device)
    n_parameters, n_trainable = _count_parameters(model)
    logger.info("Parameters total=%d trainable=%d device=%s", n_parameters, n_trainable, device)
    if cfg.dry_run:
        summary = {
            "run_dir": str(run_dir),
            "dry_run": True,
            "n_parameters": n_parameters,
            "n_trainable": n_trainable,
            "split_sizes": {
                part: len(prepared.split[part]) for part in ("train", "valid", "test")
            },
            "n_molecules": len(prepared.records),
            "task_names": prepared.task_names,
            "modality_names": model.modality_names,
        }
        write_json(run_dir / "dry_run.json", summary)
        logger.info("Dry run complete: %s", run_dir)
        return summary

    optimizer = _optimizer(model, cfg)
    higher_is_better = prepared.task_type == "classification"
    best_score = None
    best_epoch = None
    patience_left = cfg.train.patience
    history = []
    checkpoint_path = run_dir / "checkpoint.pt"

    for epoch in range(1, cfg.train.epochs + 1):
        train_loss = _train_one_epoch(
            model, loaders["train"], optimizer, device, prepared.task_type, cfg.train.grad_clip
        )
        validation = evaluate_loader(
            model, loaders["valid"], device, prepared.task_type, prepared.task_names
        )
        score = validation["primary"]
        improved = is_improved(score, best_score, higher_is_better)
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_primary": score,
                "val_per_task": validation["per_task"],
                "improved": improved,
            }
        )
        logger.info(
            "epoch %d train_loss=%.4f val_%s=%s%s",
            epoch,
            train_loss,
            validation["primary_metric"],
            "nan" if score is None else f"{score:.4f}",
            " *" if improved else "",
        )
        if improved:
            best_score = score
            best_epoch = epoch
            patience_left = cfg.train.patience
            _save_checkpoint(
                checkpoint_path,
                model=model,
                optimizer=optimizer,
                cfg=cfg,
                prepared=prepared,
                featurizer=featurizer,
                epoch=epoch,
                best_score=best_score,
                atom_dim=atom_dim,
                bond_dim=bond_dim,
            )
        else:
            patience_left -= 1
            if patience_left <= 0:
                logger.info("Early stopping at epoch %d", epoch)
                break

    if best_epoch is None:
        logger.warning("Validation metric was never finite. Testing the final epoch.")
        best_epoch = history[-1]["epoch"] if history else 0
        _save_checkpoint(
            checkpoint_path,
            model=model,
            optimizer=optimizer,
            cfg=cfg,
            prepared=prepared,
            featurizer=featurizer,
            epoch=best_epoch,
            best_score=best_score,
            atom_dim=atom_dim,
            bond_dim=bond_dim,
        )
    else:
        state = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])

    test_metrics = evaluate_loader(
        model, loaders["test"], device, prepared.task_type, prepared.task_names
    )
    write_prediction_tables(
        run_dir, test_metrics, prepared.task_names, model.modality_names, prefix="test"
    )
    alpha_mean = test_metrics["alpha"].mean(axis=0)
    summary = {
        "dataset": cfg.dataset,
        "ablation": cfg.ablation,
        "seed": cfg.seed,
        "task_type": prepared.task_type,
        "task_names": prepared.task_names,
        "modality_names": model.modality_names,
        "best_epoch": best_epoch,
        "best_val_primary": best_score,
        "split_sizes": {part: len(prepared.split[part]) for part in ("train", "valid", "test")},
        "n_molecules": len(prepared.records),
        "n_dropped": len(prepared.dropped),
        "n_parameters": n_parameters,
        "n_trainable": n_trainable,
        "test": scalar_metrics(test_metrics),
        "modality_weights_test_mean": {
            name: float(alpha_mean[index]) for index, name in enumerate(model.modality_names)
        },
        "smiles_encoder": cfg.model.smiles_encoder,
        "chemberta_checkpoint": cfg.model.chemberta_checkpoint,
    }
    write_json(run_dir / "metrics.json", summary)
    write_json(run_dir / "history.json", {"epochs": history})
    logger.info(
        "test %s=%s  wrote %s",
        test_metrics["primary_metric"],
        "nan" if test_metrics["primary"] is None else f"{test_metrics['primary']:.4f}",
        run_dir,
    )
    return summary


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = _parser()
    args = parser.parse_args(argv)
    if not args.demo and args.dataset is None and args.config is None:
        parser.error("Pass --dataset, --config, or --demo.")
    cfg = load_config(args.config)
    _apply_cli(cfg, args)
    if args.demo:
        apply_demo_overrides(cfg, epochs=args.epochs, batch_size=args.batch_size)
    summary = run_training(cfg)
    print(json.dumps({key: summary[key] for key in summary if key != "epochs"}, indent=2))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train AMFLM on one dataset and seed")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument(
        "--dataset",
        choices=["esol", "freesolv", "bbbp", "clintox", "demo"],
        default=None,
    )
    parser.add_argument(
        "--ablation",
        choices=["full", "no_adaptive_fusion", "no_cross_attention", "smiles_only", "graph_only"],
        default=None,
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--smiles-encoder", choices=["chemberta", "tiny"], default=None)
    parser.add_argument("--fusion-dim", type=int, default=None)
    parser.add_argument("--gnn-hidden", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--max-smiles-length", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--tasks", nargs="+", default=None)
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def _apply_cli(cfg, args) -> None:
    if args.dataset is not None:
        cfg.dataset = args.dataset
    if args.ablation is not None:
        cfg.ablation = args.ablation
    if args.seed is not None:
        cfg.seed = args.seed
    if args.epochs is not None:
        cfg.train.epochs = args.epochs
    if args.batch_size is not None:
        cfg.train.batch_size = args.batch_size
    if args.smiles_encoder is not None:
        cfg.model.smiles_encoder = args.smiles_encoder
    if args.fusion_dim is not None:
        cfg.model.fusion_dim = args.fusion_dim
    if args.gnn_hidden is not None:
        cfg.model.gnn_hidden = args.gnn_hidden
    if args.device is not None:
        cfg.device = args.device
    if args.output_dir is not None:
        cfg.output_dir = args.output_dir
    if args.data_dir is not None:
        cfg.data_dir = args.data_dir
    if args.max_smiles_length is not None:
        cfg.model.max_smiles_length = args.max_smiles_length
    if args.lr is not None:
        cfg.train.lr = args.lr
    if args.tasks is not None:
        cfg.tasks = args.tasks
    if args.dry_run:
        cfg.dry_run = True


def _train_one_epoch(model, loader, optimizer, device, task_type: str, grad_clip: float | None) -> float:
    model.train()
    total_loss = 0.0
    total_count = 0.0
    for batch in tqdm(loader, desc="train", leave=False):
        moved = batch_to_device(batch, device)
        optimizer.zero_grad(set_to_none=True)
        logits, _ = model(moved)
        loss = task_loss(logits, moved["y"], moved["y_mask"], task_type)
        if not torch.isfinite(loss):
            raise RuntimeError("Training loss became non-finite")
        loss.backward()
        if grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        count = float(moved["y_mask"].sum().item())
        total_loss += float(loss.item()) * count
        total_count += count
    return total_loss / max(total_count, 1.0)


def _optimizer(model, cfg) -> torch.optim.Optimizer:
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    smiles_lr = cfg.train.smiles_lr
    if smiles_lr is not None and model.use_smiles and cfg.model.smiles_encoder == "chemberta":
        smiles_params = [parameter for parameter in model.smiles_encoder.parameters() if parameter.requires_grad]
        smiles_ids = {id(parameter) for parameter in smiles_params}
        other = [parameter for parameter in trainable if id(parameter) not in smiles_ids]
        groups = [
            {"params": smiles_params, "lr": smiles_lr},
            {"params": other, "lr": cfg.train.lr},
        ]
        return torch.optim.AdamW(groups, weight_decay=cfg.train.weight_decay)
    return torch.optim.AdamW(trainable, lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)


def _save_checkpoint(
    path: Path,
    *,
    model,
    optimizer,
    cfg,
    prepared,
    featurizer,
    epoch: int,
    best_score: float | None,
    atom_dim: int,
    bond_dim: int,
) -> None:
    from amflm.config import config_to_dict

    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "config": config_to_dict(cfg),
            "epoch": epoch,
            "best_score": best_score,
            "task_names": prepared.task_names,
            "task_type": prepared.task_type,
            "modality_names": model.modality_names,
            "train_idx": prepared.split["train"],
            "valid_idx": prepared.split["valid"],
            "test_idx": prepared.split["test"],
            "smiles_sha256": prepared.smiles_hash,
            "scaler_mean": prepared.scaler.mean,
            "scaler_scale": prepared.scaler.scale,
            "tokenizer": featurizer.state_dict(),
            "vocab_size": featurizer.vocab_size,
            "atom_dim": atom_dim,
            "bond_dim": bond_dim,
        },
        path,
    )


def _count_parameters(model) -> tuple[int, int]:
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return int(total), int(trainable)


def _generator(seed: int) -> torch.Generator:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator


def _json_split(manifest: dict) -> dict:
    payload = copy.deepcopy(manifest)
    for key in ("train_idx", "valid_idx", "test_idx", "scaffold_sizes"):
        if key in payload:
            payload[key] = [int(value) for value in payload[key]]
    return payload


if __name__ == "__main__":
    main()
