# Results

Commit small metric summaries, comparison figures and explanations here after experiments run. No model results have been added to this repository yet.

`scripts/export_results.py` (the last cell of `notebooks/04_analysis.ipynb`) writes:

| File | Contents |
| --- | --- |
| `run_log.csv` | One row per model, setting, category and seed: status, training time, GPU, config hash, checkpoint location, validation/test score files, reload command |
| `auroc.csv` | Changed-light and regular-light AUROC by category, setting and seed |
| `primary_metric.csv`, `summary_by_setting.csv`, `per_run_metrics.csv` | Full metric tables |
| `bootstrap_comparisons.csv` | Paired scene-cluster bootstrap differences with 95% CIs |
| `cost.csv`, `latency.csv` | Training time / memory and inference latency |
| `results.md` | All tables in markdown, with the H1/H2 verdicts |
| `figures/` | Per-condition AUROC charts and error-analysis figures |
| `reproduction.md` | (Member 1) independent reproduction of one rice score |

Paths in `run_log.csv` are relative to the shared `outputs/` folder (`<output_root>`). Keep weights, full prediction dumps and run directories outside Git. Do not replace missing results with example scores.
