# Results

Runs found: 3  |  with val scores: 3  |  with test scores: 3

## Training cost

| category | model | setting | seed | train_steps | train_seconds | sec_per_step | peak_train_memory_gb (last session) | n_trainable_params | gpu | torch |
|---|---|---|---|---|---|---|---|---|---|---|
| rice | efficientad | S00 | 11 | 40000 | 766.3 | 0.01916 | 6.88 | 5392384 | NVIDIA GeForce RTX 4080 SUPER | 2.14.1+cu130 |
| rice | efficientad | S00 | 22 | 40000 | 766.8 | 0.01917 | 6.88 | 5392384 | NVIDIA GeForce RTX 4080 SUPER | 2.14.1+cu130 |
| rice | efficientad | S00 | 33 | 40000 | 763.4 | 0.01908 | 1.122 | 5392384 | NVIDIA GeForce RTX 4080 SUPER | 2.14.1+cu130 |

## Inference latency

| category | model | setting | seed | n_images | tiles_per_image | infer_batch_size | resize_scale | preprocess_ms | forward_ms | forward_ms_std | forward_ms_per_tile | postprocess_ms | total_ms | peak_infer_memory_gb | n_params | gpu | torch | cuda |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rice | efficientad | S00 | 11 | 25 | 80 | 16 | 1 | 126.1 | 255 | 1.499 | 3.187 | 7.06 | 388.1 | 1.153 | 8086528 | NVIDIA GeForce RTX 4080 SUPER | 2.14.1+cu130 | 13.0 |

## Validation (normal, regular light) score diagnostics

The 95% column is the decision threshold used for recall/FPR.

| category | model | setting | seed | count | mean | std | 50% | 95% | max |
|---|---|---|---|---|---|---|---|---|---|
| rice | efficientad | S00 | 11 | 35.0000 | 4.8317 | 21.3073 | 0.5916 | 5.5780 | 126.8232 |
| rice | efficientad | S00 | 22 | 35.0000 | 5.0299 | 22.3221 | 0.7324 | 6.0769 | 132.8275 |
| rice | efficientad | S00 | 33 | 35.0000 | 5.0210 | 23.2825 | 0.5414 | 6.4924 | 138.4214 |

## Primary metric (shifted-light AUROC, equal weight per category)

| model | setting | primary_mean | primary_std | n_seeds | n_categories | category |
|---|---|---|---|---|---|---|
| efficientad | S00 | 0.5888 | 0.0132 | 3 | 1 | all |

## Per-run metrics

| model | setting | seed | category | auroc_shifted | auroc_regular | auprc_shifted | recall_shifted | fpr_shifted | recall_regular | fpr_regular | threshold |
|---|---|---|---|---|---|---|---|---|---|---|---|
| efficientad | S00 | 11 | rice | 0.6038 | 0.8571 | 0.7463 | 0.4933 | 0.3429 | 0.0667 | 0.0000 | 5.5780 |
| efficientad | S00 | 22 | rice | 0.5790 | 0.8286 | 0.7290 | 0.4800 | 0.3429 | 0.0000 | 0.0000 | 6.0769 |
| efficientad | S00 | 33 | rice | 0.5836 | 0.8000 | 0.7342 | 0.3600 | 0.3429 | 0.0000 | 0.0000 | 6.4924 |

## Per-condition AUROC

| model | setting | seed | category | auroc_regular | auroc_overexposed | auroc_underexposed | auroc_shift_1 | auroc_shift_2 | auroc_shift_3 |
|---|---|---|---|---|---|---|---|---|---|
| efficientad | S00 | 11 | rice | 0.8571 | 0.6476 | 0.7714 | 0.5143 | 0.7810 | 0.5143 |
| efficientad | S00 | 22 | rice | 0.8286 | 0.6286 | 0.7333 | 0.4762 | 0.7333 | 0.5333 |
| efficientad | S00 | 33 | rice | 0.8000 | 0.4667 | 0.8190 | 0.4762 | 0.7048 | 0.5429 |
