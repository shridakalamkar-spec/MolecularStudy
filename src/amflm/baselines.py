"""Morgan fingerprint + random forest on the same scaffold split as AMFLM."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from amflm.config import load_config
from amflm.data import prepare_data, split_manifest, write_json
from amflm.environment import capture_environment
from amflm.metrics import score_predictions
from amflm.train import set_seed

logger = logging.getLogger("amflm")

N_ESTIMATORS = 500


def run_random_forest(cfg, frame=None, n_estimators: int = N_ESTIMATORS) -> dict:
    set_seed(cfg.seed, deterministic=False)
    prepared = prepare_data(cfg, frame)
    run_dir = Path(cfg.output_dir) / cfg.dataset / "random_forest" / f"seed_{cfg.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    environment = capture_environment()
    environment["device"] = "cpu"
    write_json(run_dir / "environment.json", environment)
    write_json(run_dir / "split.json", split_manifest(prepared, cfg))

    train_idx = _complete(prepared, prepared.split["train"])
    valid_idx = prepared.split["valid"]
    test_idx = prepared.split["test"]
    if not train_idx:
        raise RuntimeError("Random forest training split has no fully labeled molecules")

    model = _fit_forest(prepared, train_idx, cfg.seed, n_estimators)
    valid_metrics = _score_split(model, prepared, valid_idx)
    test_metrics = _score_split(model, prepared, test_idx)
    summary = {
        "dataset": cfg.dataset,
        "ablation": "random_forest",
        "seed": cfg.seed,
        "task_type": prepared.task_type,
        "task_names": prepared.task_names,
        "model": {
            "type": "random_forest",
            "n_estimators": n_estimators,
            "max_features": "sqrt",
            "fingerprint": "morgan",
            "radius": cfg.model.fingerprint_radius,
            "n_bits": cfg.model.fingerprint_bits,
            "chirality": cfg.model.fingerprint_chirality,
            "scaled": False,
            "n_jobs": 1,
        },
        "split_sizes": {
            "train": len(prepared.split["train"]),
            "train_complete": len(train_idx),
            "valid": len(valid_idx),
            "test": len(test_idx),
        },
        "n_molecules": len(prepared.records),
        "valid": _scalars(valid_metrics),
        "test": _scalars(test_metrics),
    }
    write_json(run_dir / "metrics.json", summary)
    logger.info(
        "random forest test %s=%s",
        test_metrics["primary_metric"],
        "nan" if test_metrics["primary"] is None else f"{test_metrics['primary']:.4f}",
    )
    return summary


def _fit_forest(prepared, indices: list[int], seed: int, n_estimators: int):
    features, labels = _xy(prepared, indices)
    if prepared.task_type == "regression":
        model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_features="sqrt",
            random_state=seed,
            n_jobs=1,
        )
        target = labels.ravel() if labels.shape[1] == 1 else labels
        model.fit(features, target)
        return model
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_features="sqrt",
        random_state=seed,
        n_jobs=1,
    )
    target = labels.astype(int)
    target = target.ravel() if target.shape[1] == 1 else target
    model.fit(features, target)
    return model


def _score_split(model, prepared, indices: list[int]) -> dict:
    features, labels, mask = _xy(prepared, indices, return_mask=True)
    if prepared.task_type == "regression":
        prediction = np.asarray(model.predict(features), dtype=np.float64)
        if prediction.ndim == 1:
            prediction = prediction.reshape(-1, 1)
    else:
        prediction = _positive_probabilities(model, features, labels.shape[1])
    return score_predictions(
        labels,
        prediction.astype(np.float64),
        mask,
        prepared.task_names,
        prepared.task_type,
    )


def _positive_probabilities(model, features: np.ndarray, n_tasks: int) -> np.ndarray:
    probabilities = model.predict_proba(features)
    if n_tasks == 1:
        return _positive_column(probabilities, model.classes_).reshape(-1, 1)
    columns = [
        _positive_column(task_probabilities, task_classes)
        for task_probabilities, task_classes in zip(probabilities, model.classes_)
    ]
    return np.column_stack(columns)


def _positive_column(probabilities: np.ndarray, classes) -> np.ndarray:
    probabilities = np.asarray(probabilities)
    if probabilities.ndim == 1:
        probabilities = probabilities.reshape(-1, 1)
    class_list = [int(value) for value in np.asarray(classes).tolist()]
    if 1 in class_list:
        return probabilities[:, class_list.index(1)]
    return np.zeros(probabilities.shape[0], dtype=np.float64)


def _xy(prepared, indices: list[int], return_mask: bool = False):
    features = np.stack([prepared.records[index].fingerprint for index in indices])
    labels = np.stack([prepared.records[index].y for index in indices]).astype(np.float64)
    mask = np.stack([prepared.records[index].y_mask for index in indices]).astype(np.float64)
    if return_mask:
        return features, labels, mask
    return features, labels


def _complete(prepared, indices: list[int]) -> list[int]:
    return [index for index in indices if float(prepared.records[index].y_mask.min()) > 0.5]


def _scalars(metrics: dict) -> dict:
    payload = {
        "primary_metric": metrics["primary_metric"],
        "primary": metrics["primary"],
        "higher_is_better": metrics["higher_is_better"],
        "per_task": metrics["per_task"],
    }
    if "rmse" in metrics:
        payload["rmse"] = metrics["rmse"]
    if "roc_auc" in metrics:
        payload["roc_auc"] = metrics["roc_auc"]
    return payload


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Train a Morgan fingerprint random forest baseline")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--dataset", choices=["esol", "freesolv", "bbbp", "clintox", "demo"], default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--trees", type=int, default=N_ESTIMATORS)
    args = parser.parse_args(argv)
    if args.dataset is None and args.config is None:
        parser.error("Pass --dataset or --config.")
    cfg = load_config(args.config)
    if args.dataset is not None:
        cfg.dataset = args.dataset
    if args.seed is not None:
        cfg.seed = args.seed
    if args.output_dir is not None:
        cfg.output_dir = args.output_dir
    if args.data_dir is not None:
        cfg.data_dir = args.data_dir
    summary = run_random_forest(cfg, n_estimators=args.trees)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
