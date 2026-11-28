# Reusable code (`src/lightad`)

The shared library used by `scripts/` and `notebooks/`. See [docs/code_guide.md](../docs/code_guide.md) for the full map.

| Module | What it does |
| --- | --- |
| `config.py` | Loads `configs/base.yaml`, applies `--set section.key=value` overrides, expands `${MVTEC_AD2_ROOT}`, hashes the protocol |
| `data.py` | Split/scene/lighting manifest, resized image cache, 256×256 edge-aligned tiling, anomaly-map stitching |
| `lighting.py` | The four settings (S00/S10/S01/S11) and native EfficientAD autoencoder jitter, using separate random streams |
| `imagenette.py` | Imagenette auxiliary images packed into one `.npy` array (fast to read from Drive) |
| `models/efficientad.py` | EfficientAD-S teacher/student/autoencoder (follows Anomalib), pretrained-teacher loader |
| `models/ref_autoencoder.py` | Small convolutional autoencoder reference model |
| `train.py` | Resumable training for both models, teacher statistics, map normalisation quantiles |
| `inference.py` | Tiled inference → anomaly map → image score (max) |
| `metrics.py` | AUROC, AUPRC, recall/FPR at the validation threshold, paired scene-cluster bootstrap |
| `report.py` | Result tables, H1/H2 verdicts, figures |

Tests: `python -m pytest -q` from the repo root.
