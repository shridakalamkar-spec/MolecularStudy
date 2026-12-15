"""Summarize completed runs as mean ± sample standard deviation."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def collect(root: Path) -> list[dict]:
    rows = []
    for path in sorted(root.rglob("metrics.json")):
        payload = json.loads(path.read_text())
        test = payload.get("test") or {}
        if "primary" not in test and "rmse" not in test and "roc_auc" not in test:
            continue
        value = test.get("primary")
        if value is None:
            value = test.get("rmse", test.get("roc_auc"))
        rows.append(
            {
                "dataset": payload.get("dataset"),
                "ablation": payload.get("ablation"),
                "seed": payload.get("seed"),
                "metric": test.get("primary_metric") or ("rmse" if "rmse" in test else "roc_auc"),
                "value": value,
                "path": str(path),
            }
        )
    return rows


def summarize(rows: list[dict]) -> list[dict]:
    grouped: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[(row["dataset"], row["ablation"], row["metric"])].append(row)
    summary = []
    for (dataset, ablation, metric), members in sorted(grouped.items()):
        values = [float(member["value"]) for member in members if member["value"] is not None]
        mean = float(np.mean(values)) if values else None
        std = float(np.std(values, ddof=1)) if len(values) > 1 else (0.0 if values else None)
        summary.append(
            {
                "dataset": dataset,
                "ablation": ablation,
                "metric": metric,
                "n": len(values),
                "mean": mean,
                "std": std,
                "seeds": [member["seed"] for member in members],
            }
        )
    return summary


def format_table(summary: list[dict]) -> str:
    header = f"{'dataset':<12} {'ablation':<22} {'metric':<10} {'n':>3} {'mean':>10} {'std':>10}"
    lines = [header, "-" * len(header)]
    for row in summary:
        mean = "nan" if row["mean"] is None else f"{row['mean']:.4f}"
        std = "nan" if row["std"] is None else f"{row['std']:.4f}"
        lines.append(
            f"{str(row['dataset']):<12} {str(row['ablation']):<22} {row['metric']:<10} "
            f"{row['n']:>3} {mean:>10} {std:>10}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Aggregate AMFLM metrics.json files")
    parser.add_argument("root", type=Path, nargs="?", default=Path("runs"))
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    rows = collect(args.root)
    summary = summarize(rows)
    print(format_table(summary))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["dataset", "ablation", "metric", "n", "mean", "std", "seeds"],
            )
            writer.writeheader()
            for row in summary:
                payload = dict(row)
                payload["seeds"] = " ".join(str(seed) for seed in row["seeds"])
                writer.writerow(payload)


if __name__ == "__main__":
    main()
