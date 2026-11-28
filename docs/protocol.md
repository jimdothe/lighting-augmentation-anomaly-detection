# Evaluation protocol

These rules must be settled before `scripts/freeze_protocol.py` runs. After the freeze, the test set is scored once and nothing is changed.

## Fixed rules
- **Data:** official MVTec AD 2 splits. Train and validation are normal, regular-light images. `test_public` has labels. `test_private*` is never used, except for the optional server submission.
- **Preprocessing:** resize by `data.resize_scale`, then cut into `tile_size` 256 tiles with stride 256, the last tile aligned to the edge. Teacher feature normalisation uses training tiles only.
- **Augmentation at evaluation:** none.
- **Map normalisation:** the EfficientAD student-teacher and autoencoder maps are scaled with their 0.9 and 0.995 quantiles on validation images, then averaged.
- **Image score:** max of the stitched anomaly map, kept at 1/4 resolution.
- **Threshold:** 95th percentile of the run's validation scores. It affects recall and FPR only, not AUROC.
- **Checkpoint:** the final training step. There is no early stopping and no checkpoint selection.
- **Primary metric:** image AUROC over the 5 non-regular conditions pooled within each category, then averaged equally across categories.
- **Uncertainty:** paired, stratified scene-cluster bootstrap, 2,000 iterations, seed 2026, 95% percentile CI. Each setting's AUROC is the mean over seeds.
- **H1:** S11 − S00 shifted AUROC has a CI lower bound above 0 in at least one category.
- **H2:** S11 − S00 regular AUROC. *Supported* if the CI lower bound is ≥ −0.02. *Inconclusive* if the point estimate is ≥ −0.02 but the CI goes below it. *Not supported* otherwise.

## Decisions log (fill in during the project)
| Date | Decision | Reason | Evidence (file) |
|---|---|---|---|
| 2026-11-28 | Froze the three final Rice S00 checkpoints and scoring configuration before evaluating `test_public`. | The team requested standalone baseline metrics ahead of the other settings. The scope of this freeze is S00, seeds 11, 22 and 33. | [S00 freeze record](../results/rice_s00_freeze.json) and [run log](../results/run_log.csv) |
| | Scope: Rice only / Rice + Walnuts | pilot forecast | `outputs/runs_pilot/...` and `status.py` output |
| | resize_scale = 1.0 (80 tiles, team plan) or 0.5 | pilot timing and validation diagnostics | `outputs/benchmarks_pilot*` |
| | Test-image pixel statistics used in the data audit? (yes/no) | | `outputs/inspect/lighting_stats.csv` |
| | Protocol frozen | all planned runs done | `outputs/PROTOCOL_FROZEN.json` |

## Deviations from the proposal
- Rice S00 public-test scores were available before the other settings were trained. Future comparisons should disclose this timing, retain the prespecified settings and reuse these saved scores. The full-study freeze should verify the three checkpoint hashes against the S00 freeze record.
- EfficientAD-S is re-implemented following Anomalib's torch model, with Anomalib's pretrained teacher weights, rather than trained through Anomalib's own trainer. See `docs/code_guide.md`.
- (Add any others here, with the date and reason.)
