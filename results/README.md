# Rice study results

The complete Rice study contains 15 runs:

- Reference Autoencoder (`REF`), seeds 11, 22, and 33;
- EfficientAD without extra lighting augmentation (`S00`), seeds 11, 22, and 33;
- brightness-only augmentation (`S10`), seeds 11, 22, and 33;
- contrast-only augmentation (`S01`), seeds 11, 22, and 33;
- brightness-plus-contrast augmentation (`S11`), seeds 11, 22, and 33.

The primary metric is image AUROC pooled over the five changed-light conditions. The final shifted-light means are:

| Setting | Shifted-light AUROC |
| --- | ---: |
| S00 | 0.5863 |
| S10 | 0.6061 |
| S01 | 0.5870 |
| S11 | 0.6239 |

S11 improves over S00 by `+0.0376` AUROC with a 95% scene-cluster bootstrap interval of `[0.0028, 0.0735]`. The regular-light difference is positive in the point estimate but its interval includes a possible decrease, so the regular-light safety conclusion is inconclusive.

## Published files

| File | Contents |
| --- | --- |
| `rice_full_freeze.json` | Full 15-run protocol freeze and checkpoint hashes |
| `run_log.csv` | One row per model, setting, category, and seed |
| `auroc.csv` | Changed-light and regular-light AUROC |
| `primary_metric.csv`, `summary_by_setting.csv`, `per_run_metrics.csv` | Full metric tables |
| `bootstrap_comparisons.csv` | Paired scene-cluster bootstrap differences and 95% CIs |
| `cost.csv`, `latency.csv` | Training cost and inference latency |
| `results.md` | Complete generated report with H1/H2 verdicts |
| `error_counts_by_condition.csv` | Error-analysis counts by lighting condition |
| `figures/` | Per-condition AUROC and representative error figures |

The older `rice_s00_freeze.json` and `rice_s00_handoff.md` are retained as historical records of the standalone S00 handoff that occurred before the remaining settings were trained.

## Artifact storage

GitHub contains the lightweight result tables, figures, and protocol metadata. The 15 model checkpoints, full score dumps, pretrained assets, raw data, cache, and archive bundles are stored outside GitHub in the verified local/cloud handoff bundle. Paths in `run_log.csv` are relative to the experiment `outputs/` folder.

Do not replace missing results with example scores. Re-run the documented pipeline or use the verified checkpoint bundle when reproducing a result.
