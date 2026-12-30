# Reviewer revision — reproducibility bundle

Base public commit: fd6957c9250f5eaa6dc78abd3fc045e6a960ee25.
This revision is published on the reviewer-revision branch. The archived
CPU experiment outputs are under results/reviewer_cpu/. The original six named literature neural models remain
historical comparisons; the new Random Forest and Extra Trees controls are not
reproductions of those methods.

## Executed CPU benchmark
Use Linux/Python 3.12 with numpy, pandas, scipy, scikit-learn, matplotlib and RDKit.
Install the normal requirements on a GPU host for neural training; CPU experiments
do not need Torch. Data are downloaded from DeepChem's MoleculeNet bucket when
missing. Each of the two fingerprint methods uses 500 trees, sqrt feature
subsampling, Morgan radius 2 / 2048 bits, separate task fits with observed-label
training entries, and the original scaffold splitting and filtering functions.
No validation tuning was performed. Test observations with missing labels are
masked. ClinTox macro-averages eligible tasks.

Run from the project root:
```bash
export PYTHONPATH=src
python -m amflm.cpu_benchmarks --data-dir data/raw --output-dir cpu_runs
python -m amflm.statistical_validation cpu_runs --out cpu_results --reference fingerprint_extra_trees --baselines fingerprint_rf --ablations
```

The paired CPU comparison is exploratory: Extra Trees vs Random Forest, not
AMFLM vs either model; four comparisons form one Holm family. Positive difference
favors Extra Trees. Seed-wise results quantify fit variability on the fixed
test set, not uncertainty across scaffold partitions. CIs are t-based pointwise
intervals; paired t tests assume approximately normal paired differences;
Wilcoxon is a sensitivity analysis (unadjusted). Undefined effect sizes/tests
are not replaced with zeros.

## Neural runs (not executed here)
```bash
pip install -e '.[dev]'
./run_reviewer.sh
```
The runner repeats AMFLM and four ablations for 10 seeds and 4 datasets (200
neural fits). CPU controls add 80 fits. The reference configuration is not
verification of historical Table 3. The statistical program rejects duplicate
runs, split fingerprint/indices/version/task/source hash mismatches, invalid
metrics and incomplete comparison families for Holm adjustment. Use the
same RDKit version and raw data with all models. Existing training logs include
resolved config, environment, split, best epoch, and predictions. Verify exact
checkpoint revision and dependency versions on the GPU host. Reproducing six
external named baselines requires their official implementations and matched
protocols; no substitute neural architecture is labeled as one of them.

## Tests
Four statistical unit tests were run directly in this environment; full neural
tests and the GPU pipeline were not run. See the execution results bundle.

## Archived CPU results
See [results/reviewer_cpu/README.md](results/reviewer_cpu/README.md) for the
complete archived predictions, manifests, statistics, and verification instructions.
