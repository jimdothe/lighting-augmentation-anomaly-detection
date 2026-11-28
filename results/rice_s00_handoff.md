# Rice S00 model handoff

The bundle `rice_s00_handoff.zip` in the **DATA 255 DL Group Project** shared drive contains the final 40,000-step EfficientAD-S checkpoints for seeds 11, 22 and 33. Each run includes its config, training log, environment, and per-image scores for 35 normal validation images and 132 labeled public test images. All three checkpoints were frozen before public-test inference on November 28, 2026. [Freeze record](rice_s00_freeze.json) · [Run log](run_log.csv)

## Reload a model

1. From the project repository, extract the ZIP into `workspace/handoff/`. The archive contains a top-level `rice_s00/` directory. The `<output_root>` in the run log means `workspace/handoff/rice_s00/outputs`.
2. Use the repository's Python environment and set `MVTEC_AD2_ROOT` to the local directory containing `rice/`. The model loader uses the current machine's data and cache paths. The stored scores and metrics can be read directly without the dataset.
3. To reproduce seed 11 validation scores, run the following in PowerShell from the repository root with the environment activated. The evaluator writes `scores_val.csv` in the extracted run directory. The run log gives the corresponding commands for seeds 22 and 33.

```powershell
$OUTPUT_ROOT = (Resolve-Path 'workspace/handoff/rice_s00/outputs').Path
python scripts/evaluate.py --device cuda --split val --overwrite --run_dir "$OUTPUT_ROOT/runs/rice/efficientad_S00_seed11"
```

For a reload check, seed 11 scored `validation/good/000_regular.png` at **0.5428264** on the recorded RTX 4080 SUPER environment. Small floating-point differences can occur across devices.

## Public-test metrics

Each of the 22 physical scenes has six lighting views. Regular light contains 7 normal and 15 anomalous images. Changed light pools 35 normal and 75 anomalous images across the five other views. Each entry below is the arithmetic mean of three per-seed metrics. AUPRC uses average precision. Recall and false-positive rate use each seed's 95th-percentile normal-validation cutoff and a strict greater-than alarm rule.

| Public test subset | Image AUROC | AUPRC | Recall | False-positive rate |
|---|---:|---:|---:|---:|
| Changed lighting pooled | 0.5888 | 0.7365 | 0.4444 | 0.3429 |
| Regular lighting | 0.8286 | 0.8894 | 0.0222 | 0.0000 |

The validation cutoffs were 5.5780, 6.0769 and 6.4924 for seeds 11, 22 and 33 respectively. The [per-run table](per_run_metrics.csv) includes each lighting condition and cutoff. The [latency benchmark](latency.csv) measured 388.1 ms per full Rice image on the RTX 4080 SUPER, using seed 11, 80 tiles per image, five warm-up images and 25 measured images.

Retain the supplied per-image test scores for subsequent study analysis. They were produced with configuration hash `6430d34a95f1`; the freeze record gives the SHA-256 digest for each checkpoint.
