# Evaluation protocol

These rules are settled before `scripts/freeze_protocol.py` runs. After the full-study freeze, the public test set is scored once and the scoring rules are not changed.

## Fixed rules

- **Data:** official MVTec AD 2 Rice splits. Train and validation are normal, regular-light images. `test_public` has labels. `test_private*` is never used except for an optional server submission.
- **Preprocessing:** resize by `data.resize_scale`, then cut into 256x256 tiles with stride 256; the last tile is aligned to the image edge. Teacher feature normalization uses training tiles only.
- **Augmentation at evaluation:** none.
- **Map normalization:** EfficientAD student-teacher and autoencoder maps use their 0.9 and 0.995 validation quantiles, then are averaged.
- **Image score:** maximum of the stitched anomaly map at one-quarter resolution.
- **Threshold:** 95th percentile of each run's normal validation scores. It affects recall and FPR, not AUROC.
- **Checkpoint:** final training step; there is no early stopping or checkpoint selection.
- **Primary metric:** image AUROC pooled over the five non-regular conditions within Rice.
- **Uncertainty:** paired, stratified scene-cluster bootstrap, 2,000 iterations, seed 2026, 95% percentile CI.
- **H1:** S11 minus S00 shifted-light AUROC has a CI lower bound above 0.
- **H2:** S11 minus S00 regular-light AUROC is supported only when the CI lower bound is at least -0.02; otherwise it is inconclusive or not supported according to the prespecified rule.

## Decisions log

| Date | Decision | Reason | Evidence |
| --- | --- | --- | --- |
| 2026-11-28 | Froze the three final Rice S00 checkpoints before the remaining study settings were trained. | The team requested standalone baseline metrics ahead of the other settings. | [S00 freeze record](../results/rice_s00_freeze.json) |
| 2026-11-28 | Selected Rice-only scope. | The pilot forecast supported the Rice minimum within the available training budget. | `outputs/runs_pilot/...` and `status.py` output |
| 2026-11-28 | Used `resize_scale=1.0`, producing 80 tiles per full Rice image. | This matched the team plan and pilot validation diagnostics. | `outputs/benchmarks_pilot*` |
| 2026-11-28 | Completed and froze the full Rice 15-run study. | REF, S00, S01, S10, and S11 were each trained with seeds 11, 22, and 33 before final analysis. | [Full freeze record](../results/rice_full_freeze.json) and [results report](../results/results.md) |

## Deviations from the proposal

- Rice S00 public-test scores were available before the other settings were trained. This timing is retained and disclosed; the full study uses the prespecified settings and the same scoring protocol.
- EfficientAD-S is re-implemented using the Anomalib torch model and released pretrained teacher weights rather than Anomalib's own trainer. See `docs/code_guide.md`.
- The full study is Rice-only; Walnuts was not added because the project selected the Rice pilot scope.
