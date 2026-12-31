# Reviewer revision — completed CPU controls

This directory contains **80 actual completed fits**, not newly generated AMFLM neural results. The experiment compares fingerprint Random Forest and fingerprint Extra Trees (500 trees, Morgan radius 2, 2048 bits) over ten prespecified seeds on each of ESOL, FreeSolv, BBBP and ClinTox under one fixed scaffold partition per dataset. The original six literature models and AMFLM have not been independently rerun; do not interpret these statistics as significance tests for AMFLM.

- [Complete run archive](AMFLM_Actual_CPU_Results.zip): 80 individual run metrics, saved predictions, split manifests, and analysis outputs.
- [Seed-wise results](seed_wise_results.csv), [mean/SD and pointwise 95% confidence intervals](statistical_summary.csv), [paired tests, Holm-adjusted p-values and effect sizes](significance.csv).
- [Regression plot](regression.pdf) and [classification plot](classification.pdf).
- [Execution log](execution.log), [validation log](validation.txt), [environment](environment.json), and [baseline LaTeX table](baseline_table.tex). The [ablation table](ablation_table.tex) is an unpopulated template, not a completed experiment.

The archive is the exact previously verified artifact; SHA-256:
`68266ff8015feb734db8552dd6c364230eece0cf2e2319a119cb8eac0b520a92`.

## Recheck saved predictions

From the repository root, after installing the dependencies in `requirements.txt`:

```bash
unzip results/reviewer_cpu/AMFLM_Actual_CPU_Results.zip -d reproduced_cpu_archive
PYTHONPATH=src python -m amflm.verify_cpu_results reproduced_cpu_archive/cpu_runs
```

All 80 run-level test metrics were independently rescored against archived predictions and test indices at publication. The paired statistical tests compare Extra Trees against Random Forest only. The neural pipeline in `run_reviewer.sh` requires a suitable GPU/software environment; it was not executed. See [reviewer revision notes](../../REVIEWER_REVISION.md).
