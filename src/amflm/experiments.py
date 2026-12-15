"""Repeat AMFLM training across datasets, ablations, and seeds."""

from __future__ import annotations

import argparse
import json
import logging

from amflm.config import load_config
from amflm.train import run_training

logger = logging.getLogger("amflm")

DATASETS = ["esol", "freesolv", "bbbp", "clintox", "demo"]
ABLATIONS = [
    "full",
    "no_adaptive_fusion",
    "no_cross_attention",
    "smiles_only",
    "graph_only",
]


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Train AMFLM across seeds and ablations")
    parser.add_argument("--config", default=None)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=None)
    parser.add_argument("--ablations", nargs="+", choices=ABLATIONS, default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--smiles-encoder", choices=["chemberta", "tiny"], default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--data-dir", default=None)
    args = parser.parse_args(argv)
    if args.config is None and args.datasets is None:
        parser.error("Pass --config or --datasets.")

    datasets = args.datasets
    if datasets is None:
        datasets = [load_config(args.config).dataset]
    ablations = args.ablations
    seeds = args.seeds
    summaries = []
    for dataset in datasets:
        for ablation in ablations or [load_config(args.config).ablation if args.config else "full"]:
            seed_list = seeds or [load_config(args.config).seed if args.config else 42]
            for seed in seed_list:
                cfg = load_config(args.config)
                cfg.dataset = dataset
                cfg.ablation = ablation
                cfg.seed = seed
                if args.smiles_encoder is not None:
                    cfg.model.smiles_encoder = args.smiles_encoder
                if args.epochs is not None:
                    cfg.train.epochs = args.epochs
                if args.device is not None:
                    cfg.device = args.device
                if args.output_dir is not None:
                    cfg.output_dir = args.output_dir
                if args.data_dir is not None:
                    cfg.data_dir = args.data_dir
                logger.info("Running %s / %s / seed %d", dataset, ablation, seed)
                summaries.append(run_training(cfg))
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
