#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=src
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONHASHSEED=0
SEEDS=(13 21 42 87 100 123 202 340 512 1024)
python -m amflm.cpu_benchmarks --data-dir data/raw --output-dir cpu_runs
python -m amflm.statistical_validation cpu_runs --out cpu_results --reference fingerprint_extra_trees --baselines fingerprint_rf --ablations
python -c 'import torch; assert torch.cuda.is_available(), "CUDA GPU required for reference-scale neural runs"'
python -m amflm.experiments --config configs/reviewer.yaml --datasets esol freesolv bbbp clintox --ablations full no_adaptive_fusion no_cross_attention smiles_only graph_only --seeds "${SEEDS[@]}" --output-dir reviewer_runs --device cuda
python -m amflm.statistical_validation reviewer_runs cpu_runs --out reviewer_results
