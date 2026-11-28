# Results

Runs found: 15  |  with val scores: 15  |  with test scores: 15

## Training cost

| category | model | setting | seed | train_steps | train_seconds | sec_per_step | peak_train_memory_gb (last session) | n_trainable_params | gpu | torch |
|---|---|---|---|---|---|---|---|---|---|---|
| rice | refae | REF | 11 | 10000 | 187.1 | 0.01871 | 0.366 | 1529475 | NVIDIA A100-PCIE-40GB | 2.14.1+cu130 |
| rice | refae | REF | 22 | 10000 | 186.7 | 0.01867 | 0.366 | 1529475 | NVIDIA A100-PCIE-40GB | 2.14.1+cu130 |
| rice | refae | REF | 33 | 10000 | 187.3 | 0.01873 | 0.366 | 1529475 | NVIDIA A100-PCIE-40GB | 2.14.1+cu130 |
| rice | efficientad | S00 | 11 | 40000 | 1038 | 0.02595 | 6.88 | 5392384 | NVIDIA A100-PCIE-40GB | 2.14.1+cu130 |
| rice | efficientad | S00 | 22 | 40000 | 1038 | 0.02594 | 6.879 | 5392384 | NVIDIA A100-PCIE-40GB | 2.14.1+cu130 |
| rice | efficientad | S00 | 33 | 40000 | 1037 | 0.02593 | 6.88 | 5392384 | NVIDIA A100-PCIE-40GB | 2.14.1+cu130 |
| rice | efficientad | S10 | 11 | 40000 | 1046 | 0.02615 | 6.88 | 5392384 | NVIDIA A100-PCIE-40GB | 2.14.1+cu130 |
| rice | efficientad | S10 | 22 | 40000 | 1033 | 0.02582 | 6.879 | 5392384 | NVIDIA A100-PCIE-40GB | 2.14.1+cu130 |
| rice | efficientad | S10 | 33 | 40000 | 1041 | 0.02603 | 6.879 | 5392384 | NVIDIA A100-PCIE-40GB | 2.14.1+cu130 |
| rice | efficientad | S01 | 11 | 40000 | 1041 | 0.02602 | 6.879 | 5392384 | NVIDIA A100-PCIE-40GB | 2.14.1+cu130 |
| rice | efficientad | S01 | 22 | 40000 | 1030 | 0.02575 | 6.879 | 5392384 | NVIDIA A100-PCIE-40GB | 2.14.1+cu130 |
| rice | efficientad | S01 | 33 | 40000 | 1031 | 0.02578 | 6.88 | 5392384 | NVIDIA A100-PCIE-40GB | 2.14.1+cu130 |
| rice | efficientad | S11 | 11 | 40000 | 1038 | 0.02595 | 6.879 | 5392384 | NVIDIA A100-PCIE-40GB | 2.14.1+cu130 |
| rice | efficientad | S11 | 22 | 40000 | 1034 | 0.02585 | 6.879 | 5392384 | NVIDIA A100-PCIE-40GB | 2.14.1+cu130 |
| rice | efficientad | S11 | 33 | 40000 | 1033 | 0.02582 | 6.879 | 5392384 | NVIDIA A100-PCIE-40GB | 2.14.1+cu130 |

## Inference latency

| category | model | setting | seed | n_images | tiles_per_image | infer_batch_size | resize_scale | preprocess_ms | forward_ms | forward_ms_std | forward_ms_per_tile | postprocess_ms | total_ms | peak_infer_memory_gb | n_params | gpu | torch | cuda |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rice | efficientad | S00 | 11 | 25 | 80 | 16 | 1 | 224.2 | 123.6 | 1.561 | 1.545 | 5.693 | 353.6 | 1.153 | 8086528 | NVIDIA A100-PCIE-40GB | 2.14.1+cu130 | 13.0 |
| rice | efficientad | S01 | 11 | 25 | 80 | 16 | 1 | 217.5 | 123.2 | 0.2644 | 1.54 | 5.95 | 346.6 | 1.153 | 8086528 | NVIDIA A100-PCIE-40GB | 2.14.1+cu130 | 13.0 |
| rice | efficientad | S10 | 11 | 25 | 80 | 16 | 1 | 217 | 123.3 | 0.2688 | 1.541 | 6.188 | 346.4 | 1.153 | 8086528 | NVIDIA A100-PCIE-40GB | 2.14.1+cu130 | 13.0 |
| rice | efficientad | S11 | 11 | 25 | 80 | 16 | 1 | 216.6 | 123.4 | 0.3634 | 1.542 | 6.434 | 346.4 | 1.153 | 8086528 | NVIDIA A100-PCIE-40GB | 2.14.1+cu130 | 13.0 |
| rice | refae | REF | 11 | 25 | 80 | 16 | 1 | 215.5 | 16.64 | 1.707 | 0.208 | 2.973 | 235.1 | 0.1609 | 1529475 | NVIDIA A100-PCIE-40GB | 2.14.1+cu130 | 13.0 |

## Validation (normal, regular light) score diagnostics

The 95% column is the decision threshold used for recall/FPR.

| category | model | setting | seed | count | mean | std | 50% | 95% | max |
|---|---|---|---|---|---|---|---|---|---|
| rice | refae | REF | 11 | 35.0000 | 0.0162 | 0.0041 | 0.0157 | 0.0235 | 0.0305 |
| rice | refae | REF | 22 | 35.0000 | 0.0181 | 0.0046 | 0.0174 | 0.0274 | 0.0321 |
| rice | refae | REF | 33 | 35.0000 | 0.0175 | 0.0041 | 0.0168 | 0.0244 | 0.0310 |
| rice | efficientad | S00 | 11 | 35.0000 | 5.0591 | 22.4586 | 0.6136 | 5.9146 | 133.5952 |
| rice | efficientad | S00 | 22 | 35.0000 | 5.1587 | 23.1945 | 0.6813 | 6.5923 | 137.9595 |
| rice | efficientad | S00 | 33 | 35.0000 | 4.9848 | 22.9744 | 0.4909 | 5.9585 | 136.6479 |
| rice | efficientad | S10 | 11 | 35.0000 | 4.4663 | 20.9089 | 0.4206 | 4.5846 | 124.4227 |
| rice | efficientad | S10 | 22 | 35.0000 | 4.7930 | 21.9537 | 0.6335 | 5.3280 | 130.6126 |
| rice | efficientad | S10 | 33 | 35.0000 | 4.8549 | 23.4508 | 0.4664 | 4.3886 | 139.4323 |
| rice | efficientad | S01 | 11 | 35.0000 | 4.4989 | 20.6580 | 0.5694 | 4.0190 | 123.0396 |
| rice | efficientad | S01 | 22 | 35.0000 | 5.0004 | 22.7106 | 0.6371 | 5.9147 | 135.0634 |
| rice | efficientad | S01 | 33 | 35.0000 | 4.5350 | 21.8629 | 0.4104 | 3.9469 | 130.0233 |
| rice | efficientad | S11 | 11 | 35.0000 | 3.5868 | 17.1129 | 0.4365 | 2.5849 | 101.8545 |
| rice | efficientad | S11 | 22 | 35.0000 | 4.0311 | 19.3387 | 0.4579 | 3.1660 | 115.0552 |
| rice | efficientad | S11 | 33 | 35.0000 | 4.3022 | 21.2873 | 0.3452 | 3.4670 | 126.5174 |

## Primary metric (shifted-light AUROC, equal weight per category)

| model | setting | primary_mean | primary_std | n_seeds | n_categories | category |
|---|---|---|---|---|---|---|
| refae | REF | 0.5523 | 0.0547 | 3 | 1 | all |
| efficientad | S00 | 0.5863 | 0.0109 | 3 | 1 | all |
| efficientad | S10 | 0.6061 | 0.0148 | 3 | 1 | all |
| efficientad | S01 | 0.5870 | 0.0193 | 3 | 1 | all |
| efficientad | S11 | 0.6239 | 0.0137 | 3 | 1 | all |

## Per-run metrics

| model | setting | seed | category | auroc_shifted | auroc_regular | auprc_shifted | recall_shifted | fpr_shifted | recall_regular | fpr_regular | threshold |
|---|---|---|---|---|---|---|---|---|---|---|---|
| refae | REF | 11 | rice | 0.5341 | 0.5429 | 0.7208 | 0.2533 | 0.2286 | 0.1333 | 0.0000 | 0.0235 |
| refae | REF | 22 | rice | 0.6137 | 0.5524 | 0.7805 | 0.0533 | 0.0000 | 0.0667 | 0.0000 | 0.0274 |
| refae | REF | 33 | rice | 0.5090 | 0.4000 | 0.7177 | 0.1733 | 0.1429 | 0.1333 | 0.1429 | 0.0244 |
| efficientad | S00 | 11 | rice | 0.5977 | 0.8381 | 0.7446 | 0.4800 | 0.3429 | 0.0000 | 0.0000 | 5.9146 |
| efficientad | S00 | 22 | rice | 0.5851 | 0.8571 | 0.7360 | 0.4533 | 0.3429 | 0.0000 | 0.0000 | 6.5923 |
| efficientad | S00 | 33 | rice | 0.5760 | 0.7905 | 0.7275 | 0.3600 | 0.3429 | 0.0000 | 0.0000 | 5.9585 |
| efficientad | S10 | 11 | rice | 0.6229 | 0.8476 | 0.7596 | 0.4133 | 0.3429 | 0.0000 | 0.0000 | 4.5846 |
| efficientad | S10 | 22 | rice | 0.6004 | 0.8857 | 0.7377 | 0.4133 | 0.3429 | 0.0667 | 0.0000 | 5.3280 |
| efficientad | S10 | 33 | rice | 0.5950 | 0.8476 | 0.7214 | 0.3467 | 0.3429 | 0.0000 | 0.0000 | 4.3886 |
| efficientad | S01 | 11 | rice | 0.6034 | 0.8190 | 0.7361 | 0.4133 | 0.2857 | 0.0667 | 0.0000 | 4.0190 |
| efficientad | S01 | 22 | rice | 0.5657 | 0.8286 | 0.7106 | 0.3600 | 0.3143 | 0.0000 | 0.0000 | 5.9147 |
| efficientad | S01 | 33 | rice | 0.5920 | 0.7905 | 0.7234 | 0.3733 | 0.3429 | 0.0000 | 0.0000 | 3.9469 |
| efficientad | S11 | 11 | rice | 0.6354 | 0.8857 | 0.7515 | 0.3733 | 0.2857 | 0.0667 | 0.0000 | 2.5849 |
| efficientad | S11 | 22 | rice | 0.6274 | 0.9429 | 0.7489 | 0.4267 | 0.3143 | 0.0667 | 0.0000 | 3.1660 |
| efficientad | S11 | 33 | rice | 0.6088 | 0.8762 | 0.7219 | 0.3067 | 0.2857 | 0.0000 | 0.0000 | 3.4670 |

## Per-condition AUROC

| model | setting | seed | category | auroc_regular | auroc_overexposed | auroc_underexposed | auroc_shift_1 | auroc_shift_2 | auroc_shift_3 |
|---|---|---|---|---|---|---|---|---|---|
| refae | REF | 11 | rice | 0.5429 | 0.4000 | 0.5619 | 0.4190 | 0.6381 | 0.5238 |
| refae | REF | 22 | rice | 0.5524 | 0.4952 | 0.5524 | 0.6667 | 0.6095 | 0.7524 |
| refae | REF | 33 | rice | 0.4000 | 0.3714 | 0.6571 | 0.4190 | 0.5524 | 0.4667 |
| efficientad | S00 | 11 | rice | 0.8381 | 0.6476 | 0.7524 | 0.4857 | 0.7905 | 0.5238 |
| efficientad | S00 | 22 | rice | 0.8571 | 0.6286 | 0.7238 | 0.4667 | 0.7619 | 0.5524 |
| efficientad | S00 | 33 | rice | 0.7905 | 0.4667 | 0.7429 | 0.4667 | 0.7143 | 0.5143 |
| efficientad | S10 | 11 | rice | 0.8476 | 0.7524 | 0.7810 | 0.5238 | 0.8667 | 0.5524 |
| efficientad | S10 | 22 | rice | 0.8857 | 0.6476 | 0.7905 | 0.5048 | 0.8000 | 0.4857 |
| efficientad | S10 | 33 | rice | 0.8476 | 0.7143 | 0.7429 | 0.4762 | 0.7810 | 0.4476 |
| efficientad | S01 | 11 | rice | 0.8190 | 0.5810 | 0.8000 | 0.4762 | 0.7333 | 0.4667 |
| efficientad | S01 | 22 | rice | 0.8286 | 0.5619 | 0.7905 | 0.4476 | 0.7143 | 0.4571 |
| efficientad | S01 | 33 | rice | 0.7905 | 0.5048 | 0.8190 | 0.4476 | 0.7810 | 0.4476 |
| efficientad | S11 | 11 | rice | 0.8857 | 0.7429 | 0.7714 | 0.4952 | 0.8952 | 0.5143 |
| efficientad | S11 | 22 | rice | 0.9429 | 0.7619 | 0.8095 | 0.5238 | 0.8381 | 0.5333 |
| efficientad | S11 | 33 | rice | 0.8762 | 0.6857 | 0.8381 | 0.5143 | 0.8190 | 0.4190 |

## Paired scene-cluster bootstrap (AUROC A - B, mean over seeds)

| comparison | scope | lighting | n_scenes | n_seeds_a | n_seeds_b | auroc_a | auroc_b | diff | diff_ci_low | diff_ci_high |
|---|---|---|---|---|---|---|---|---|---|---|
| Main: S11 vs S00 | rice | shifted | 22 | 3 | 3 | 0.6239 | 0.5863 | 0.0376 | 0.0028 | 0.0735 |
| Main: S11 vs S00 | rice | regular | 22 | 3 | 3 | 0.9016 | 0.8286 | 0.0730 | -0.0540 | 0.2571 |
| Ablation 1 (brightness removed): S11 vs S01 | rice | shifted | 22 | 3 | 3 | 0.6239 | 0.5870 | 0.0368 | 0.0047 | 0.0731 |
| Ablation 1 (brightness removed): S11 vs S01 | rice | regular | 22 | 3 | 3 | 0.9016 | 0.8127 | 0.0889 | -0.0223 | 0.2349 |
| Ablation 2 (contrast removed): S11 vs S10 | rice | shifted | 22 | 3 | 3 | 0.6239 | 0.6061 | 0.0178 | -0.0057 | 0.0400 |
| Ablation 2 (contrast removed): S11 vs S10 | rice | regular | 22 | 3 | 3 | 0.9016 | 0.8603 | 0.0413 | -0.0317 | 0.1651 |
| Brightness alone: S10 vs S00 | rice | shifted | 22 | 3 | 3 | 0.6061 | 0.5863 | 0.0198 | -0.0098 | 0.0544 |
| Brightness alone: S10 vs S00 | rice | regular | 22 | 3 | 3 | 0.8603 | 0.8286 | 0.0317 | -0.1048 | 0.2350 |
| Contrast alone: S01 vs S00 | rice | shifted | 22 | 3 | 3 | 0.5870 | 0.5863 | 0.0008 | -0.0206 | 0.0217 |
| Contrast alone: S01 vs S00 | rice | regular | 22 | 3 | 3 | 0.8127 | 0.8286 | -0.0159 | -0.0889 | 0.0604 |
| EfficientAD S00 vs reference AE | rice | shifted | 22 | 3 | 3 | 0.5863 | 0.5523 | 0.0340 | -0.0909 | 0.1625 |
| EfficientAD S00 vs reference AE | rice | regular | 22 | 3 | 3 | 0.8286 | 0.4984 | 0.3302 | 0.0762 | 0.5779 |

## Hypotheses

**H1** (S11 improves shifted-light AUROC over S00 for at least one category): SUPPORTED for rice
  - rice: diff +0.0376 [+0.0028, +0.0735]
**H2** (regular-light AUROC under S11 drops by at most 2 points vs S00):
  - rice: diff +0.0730 [-0.0540, +0.2571] -> INCONCLUSIVE (point estimate within tolerance, CI extends beyond)
