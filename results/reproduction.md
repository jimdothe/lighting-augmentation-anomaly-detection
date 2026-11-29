# Reproduction note

Independent check of the released Rice scores, 28 November 2026. The model was not trained again and `scripts/evaluate.py` was not rerun. The check reads the per-image scores in the released bundle and recomputes image AUROC with `src/lightad/metrics.py`.

## Marked result

`results/rice_s00_handoff.md` marks one validation image from the earlier RTX 4080 SUPER freeze:

- Run: EfficientAD S00, seed 11
- Image: `validation/good/000_regular.png`
- Expected score on that freeze: **0.5428264**

Reload command from the handoff, after the early bundle is extracted:

```powershell
$OUTPUT_ROOT = (Resolve-Path 'workspace/handoff/rice_s00/outputs').Path
python scripts/evaluate.py --device cuda --split val --overwrite --run_dir "$OUTPUT_ROOT/runs/rice/efficientad_S00_seed11"
```

The final study trained S00 again on the A100. In the released final bundle, `outputs/runs/rice/efficientad_S00_seed11/scores_val.csv` records the same image at **0.4706523**. Those are two checkpoints. The progress report states the changed-light AUROC from the two trainings as 0.589 and 0.586. This note does not treat 0.4706523 as a rerun of 0.5428264.

## Observed table values

Expected values are `results/auroc.csv`. Observed values were recomputed from each run's `scores_test.csv` in the released bundle (132 images per run). Changed light pools the five non-regular conditions.

| Run | Expected changed | Observed changed | Difference | Expected regular | Observed regular | Difference |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| REF seed 11 | 0.5340952381 | 0.5340952381 | 0 | 0.5428571429 | 0.5428571429 | 0 |
| REF seed 22 | 0.6137142857 | 0.6137142857 | 0 | 0.5523809524 | 0.5523809524 | 0 |
| REF seed 33 | 0.5089523810 | 0.5089523810 | 0 | 0.4000000000 | 0.4000000000 | 0 |
| S00 seed 11 | 0.5977142857 | 0.5977142857 | 0 | 0.8380952381 | 0.8380952381 | 0 |
| S00 seed 22 | 0.5851428571 | 0.5851428571 | 0 | 0.8571428571 | 0.8571428571 | 0 |
| S00 seed 33 | 0.5760000000 | 0.5760000000 | 0 | 0.7904761905 | 0.7904761905 | 0 |
| S10 seed 11 | 0.6228571429 | 0.6228571429 | 0 | 0.8476190476 | 0.8476190476 | 0 |
| S10 seed 22 | 0.6003809524 | 0.6003809524 | 0 | 0.8857142857 | 0.8857142857 | 0 |
| S10 seed 33 | 0.5950476190 | 0.5950476190 | 0 | 0.8476190476 | 0.8476190476 | 0 |
| S01 seed 11 | 0.6034285714 | 0.6034285714 | 0 | 0.8190476190 | 0.8190476190 | 0 |
| S01 seed 22 | 0.5657142857 | 0.5657142857 | 0 | 0.8285714286 | 0.8285714286 | 0 |
| S01 seed 33 | 0.5920000000 | 0.5920000000 | 0 | 0.7904761905 | 0.7904761905 | 0 |
| S11 seed 11 | 0.6354285714 | 0.6354285714 | 0 | 0.8857142857 | 0.8857142857 | 0 |
| S11 seed 22 | 0.6274285714 | 0.6274285714 | 0 | 0.9428571429 | 0.9428571429 | 0 |
| S11 seed 33 | 0.6087619048 | 0.6087619048 | 0 | 0.8761904762 | 0.8761904762 | 0 |

The largest absolute difference across the 15 runs is 0. The marked final-study row is EfficientAD S00 seed 11: changed-light AUROC 0.5977142857 and regular-light AUROC 0.8380952381.
