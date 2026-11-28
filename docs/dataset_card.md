# Dataset card: MVTec AD 2, working subset

**Source:** MVTec AD 2 (Heckler-Kram et al., IJCV 2026), obtained through the AnomVerse mirror on Hugging Face (`yuxinjiang11/AnomVerse`, commit 47809f7).
**License:** CC BY-NC-SA 4.0. Non-commercial use only; credit the source; share derivatives under the same license.
**Modality:** RGB PNG, 2448 × 2048. Pixel masks exist for anomalous test images.

## Rice, as found on disk

| Split | Normal | Anomalous | Lighting conditions |
|---|---|---|---|
| train | 313 | 0 | regular only |
| validation | 35 | 0 | regular only |
| test_public | 42 (7 scenes × 6) | 90 (15 scenes × 6) | regular, overexposed, underexposed, shift_1, shift_2, shift_3 |
| test_private / test_private_mixed | 277 / 277 | unlabeled | not used |

- **Scene grouping:** each test scene number appears once per lighting condition, and good and bad scenes are numbered separately. Scene ID = `<category>/test_<good|bad>_<number>`.
- **Masks:** `test_public/ground_truth/bad/<nnn>_<condition>_mask.png`, one per anomalous image.

## Walnuts (full scope only)
Expected: train 432, validation 48, test normal 60 (10 scenes × 6), test anomalous 90 (15 scenes × 6). Fill in once downloaded and checked with `scripts/prepare_data.py`.

## Brightness of test normals relative to regular (rice, gray-level mean)
Measured during planning: underexposed ≈ 0.88×, shift_1 ≈ 0.90×, shift_2/shift_3 ≈ 0.95×, overexposed ≈ 1.12×.
All of these fall inside the augmentation range of 0.8–1.2. The shift conditions may also change light direction, which global jitter does not imitate.

## Pretraining provenance and overlap
- The EfficientAD teacher was distilled from ImageNet-pretrained features (Anomalib release `efficientad_pretrained_weights`). Imagenette, an ImageNet subset, is the auxiliary penalty data.
- No MVTec AD 2 images are part of ImageNet or Imagenette as far as is known. Record any overlap you find here.

## Integrity checks
`scripts/prepare_data.py` checks that train and validation are regular-light only, that every test scene has all six lighting views, and that every anomalous image has a mask.
