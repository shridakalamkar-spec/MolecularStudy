# Verified Colab regression results — 31 December 2026

[Download the original, unmodified Colab archive](AMFLM_actual_results_20261231T124135Z.zip). SHA-256: `23c62302e995b64bb383b8d221085b2c1546592cdeac4532dcd3866aa0134780`.

## Scope
The archive contains **140 verified model–dataset–seed fits**: 100 neural (AMFLM full and four ablations) and 40 fingerprint controls (Morgan+RF and Extra Trees) on ESOL and FreeSolv, ten seeds per model/dataset. See [progress.csv](progress.csv) and [completeness.json](supplement/colab_analysis/completeness.json). The earlier [80 CPU fits](../reviewer_cpu/README.md) remain unchanged; their 40 classification fits supply BBBP and ClinTox results for the revised manuscript. The 40 earlier CPU regression fits are not pooled or counted a second time in the primary analysis. No Colab BBBP or ClinTox runs completed; the six external neural models were not independently reproduced. Earlier Colab exports were cumulative snapshots, not extra fits.

## Results
| Model | ESOL RMSE (mean ± SD) | FreeSolv RMSE (mean ± SD) |
|---|---:|---:|
| AMFLM | 1.1119 ± 0.0433 | 2.5307 ± 0.2279 |
| Morgan+RF | 1.6718 ± 0.0090 | 4.4565 ± 0.0265 |
| Morgan+ET | 1.6310 ± 0.0073 | 4.4048 ± 0.0154 |
| Equal fusion | 1.1096 ± 0.0326 | 2.8235 ± 0.1432 |
| No attention | 1.1370 ± 0.0439 | 2.9160 ± 0.1622 |
| SMILES-only | 0.9479 ± 0.0279 | 1.8767 ± 0.1267 |
| Graph-only | 1.2216 ± 0.0277 | 2.1396 ± 0.1893 |

Lower RMSE is better. AMFLM beats the two fingerprint controls on these fixed partitions; SMILES-only is stronger on both datasets. Graph-only is stronger than AMFLM on FreeSolv. Neither the full classification analysis nor external neural comparisons are complete. No claim of universal superiority is supported.

## Reproducibility
- [Exact executed source, notebook, driver and lock](../../experiments/colab/README.md); [protocol](protocol.json); [fixed scaffold splits and test truth](reference/).
- The original archive contains per-run manifests, prediction rows, histories, completion hashes, environment records, checkpoint hash records and full source/data. Weight files were not retained.
- [Ten-seed summaries](supplement/colab_analysis/statistical_summary.csv), [seed-level scores](supplement/colab_analysis/seed_wise_results.csv), [paired t and Wilcoxon tests, confidence intervals, effect sizes and conservative Holm](supplement/colab_analysis/paired_conservative_holm.csv).
- Regression p-values are conservatively adjusted for planned families of 8 baseline and 16 ablation hypotheses using observed 4 and 8 contrasts, respectively; unobserved hypotheses contribute padding of 1 only to the calculation, not synthetic observations. CIs are pointwise. Seed variability is conditional on one fixed partition.
- The supplementary top-level statistical summary and classification secondary endpoints are from the separate earlier CPU cohort.
- Verify original archive without GPU: `python experiments/colab/verify_archive.py results/colab_20261231/AMFLM_actual_results_20261231T124135Z.zip` from repository root (NumPy, pandas, scikit-learn).
- Generate analysis and plots: `python results/colab_20261231/supplement/plot_and_analyse_colab.py` (NumPy, pandas, SciPy, Matplotlib).
- Result figures: [regression](images/cpu_regression.pdf), [classification controls](images/cpu_classification.pdf), [regression ablations](images/ablation_separate.pdf).
