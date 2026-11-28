# Results

The [Rice S00 handoff](rice_s00_handoff.md) covers three 40,000-step EfficientAD-S runs. The [run log](run_log.csv) lists the checkpoints, scores and reload commands. [Per-run metrics](per_run_metrics.csv) cover regular light, each changed-light condition and the five changed-light conditions pooled together.

Download the [verified S00 checkpoint and score bundle from the DATA 255 shared drive](https://drive.google.com/file/d/1O0rrslp4UjtL4RHPw-pBAEd7jXdqXelt/view?usp=drivesdk). The ZIP is 86,976,577 bytes. Its SHA-256 is `1433a140ee59dedc4ddb94b92c6ed1df5a5c19054062672957d7508f2a6a96a0`.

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
