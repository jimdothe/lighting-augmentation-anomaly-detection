# Code guide

How the pipeline code is organised, how to run it on Colab, and how it maps to the proposal.

## Layout

```
configs/
  study.json             planned settings (team plan, human-readable)
  base.yaml              executable config: every protocol setting, paths and runtime knobs
                         (tests/test_core.py checks it agrees with study.json)
notebooks/               run in Colab, in order
  00_setup_and_data      clone repo + unzip data, assets, manifest, integrity checks, audit figures
  01_pilot               1k-step pilot -> ms/step, memory, GPU-hour forecast
  02_train               all training runs (resumable) + validation scores + run log
  03_freeze_and_test     freeze protocol -> score test set -> latency
  04_analysis            tables, bootstrap, H1/H2 verdicts, figures, error analysis, export to results/
scripts/                 command-line entry points the notebooks call
  download_assets.py     EfficientAD teacher weights + Imagenette
  prepare_data.py        manifest (split, condition, scene id), checks, resized cache
  inspect_data.py        lighting statistics + lighting-adjustment preview
  train.py               train efficientad (any setting) or refae, any seeds; resumes
  evaluate.py            per-image scores for val/test -> scores_<split>.csv
  status.py              which runs are done / in progress + pilot forecast
  freeze_protocol.py     lock config hash + model hashes before test access
  benchmark.py           preprocessing vs forward latency, memory
  analyze.py             all tables, bootstrap CIs, hypotheses, figures
  error_analysis.py      FP/FN per condition + example figures
  export_results.py      small committable files -> results/
  make_slim_zip.sh       (laptop) zip the data without the unlabeled test_private folders
src/lightad/
  config.py              YAML loading, --set overrides, working-folder paths, protocol hash
  data.py                manifest, resized cache, tiling and map stitching
  lighting.py            S00/S10/S01/S11 brightness/contrast + native EfficientAD jitter
  imagenette.py          Imagenette auxiliary images packed into one .npy (fast reads)
  models/efficientad.py  PDN teacher/student + autoencoder, teacher weight loading
  models/ref_autoencoder.py
  train.py               resumable training loops, teacher statistics, map quantiles
  inference.py           tiled inference -> anomaly map -> image score
  metrics.py             AUROC/AUPRC/recall/FPR, validation threshold, scene bootstrap
  report.py              tables, verdicts, figures
tests/test_core.py       fast CPU unit tests (python -m pytest -q)
```

## Where things live

All paths come from one **working folder** (`project.workdir` in `configs/base.yaml`); nothing is hardcoded to a machine. Data, cache, assets and outputs are sub-folders of it, and each can still be overridden with `--set project.<key>=/path`.

| Where you run | Working folder | Set by |
|---|---|---|
| Colab | `My Drive/DATA255_lighting/` | the notebook setup cell (`DRIVE_FOLDER`) |
| Lab machine / laptop | `$LIGHTAD_WORKDIR`, default `<repo>/workspace/` (git-ignored) | environment or `.env` |

```
<workdir>/
├── code/                            Colab only: git clone of the repo (setup cell keeps it updated)
├── data/
│   ├── rice_slim.zip (or rice.zip)  <- you upload
│   └── mvtec_ad_2/rice/...          <- unpacked once by the setup cell (no test_private*)
├── cache/rice/scale1/...            resized images as .npy (built once, ~7 GB for rice)
├── assets/                          teacher weights, imagenette_train_256.npy (built once)
└── outputs/
    ├── manifests/  teacher_stats/
    ├── runs/<category>/<model>_<setting>_seed<seed>/
    │       config.yaml  train_log.csv  run_info.json  model_final.pt
    │       scores_val.csv  scores_test.csv
    ├── runs_pilot/      (excluded from analysis)
    ├── benchmarks/  analysis/  inspect/
    └── PROTOCOL_FROZEN.json
```

## Running on Colab

The code comes from **GitHub**: push your changes, and the setup cell clones the repo into `<workdir>/code` the first time and fast-forwards it to `BRANCH` every session.

**First time:**
1. Upload `rice_slim.zip` (or `rice.zip`) to `My Drive/DATA255_lighting/data/`.
2. For a private repo, create a fine-grained GitHub token (this repo only, *Contents: read-only*) and add it in Colab **Secrets** (key icon) as `GITHUB_TOKEN` with notebook access on. The token is used only for the clone/fetch command; it is never saved to `.git/config` or printed.
3. In Colab, **File → Open notebook → GitHub** (or upload `notebooks/00_setup_and_data.ipynb`), choose a GPU runtime and run all cells. Afterwards, open the notebooks from `DATA255_lighting/code/notebooks/` in Drive.

To test a branch before merging, set `BRANCH = '<branch>'` in the setup cell. The first session takes longest (about 10–20 min to unpack data into Drive, plus about 10 min to build the cache).

* **Speed:** Google Drive is far too slow for random crop reads (4–8 s/step measured on a T4). The second cell therefore copies the cache and the Imagenette array to Colab's local disk each session (`FAST_LOCAL_COPY`, about 5–10 min). Drive stays the permanent copy, and checkpoints and outputs are still written to Drive.
* **Disconnects:** each run saves `last.pt` every 2,000 steps. Re-running the same command resumes with the same data order. Finished runs are skipped.
* **Parallel work:** teammates can train different runs at the same time if the `DATA255_lighting` folder is shared with them (*Share*, then they *Add shortcut to Drive* in My Drive). Never run the same category/setting/seed twice at once.
* **Drive space:** about 12 GB for rice (zip, unpacked data, cache, Imagenette array), plus a few MB per trained model.

## Running on a lab machine or laptop

```bash
git clone <repo-url> && cd <repo>
pip install -r requirements.txt
cp .env.example .env        # optional: set LIGHTAD_WORKDIR and/or MVTEC_AD2_ROOT
python -m pytest -q
python scripts/download_assets.py
python scripts/prepare_data.py
python scripts/train.py --model efficientad --setting S00 --seed 11
```
Or open the notebooks from `notebooks/` in Jupyter: the same setup cell detects it is not on Colab and uses the working folder above. `workspace/`, `outputs/` and `.env` are ignored by Git.

## How the code follows the proposal

| Proposal item | Where |
|---|---|
| Official splits only; normalisation fit on training normals | `data.py` (no re-splitting). Teacher channel statistics come from un-augmented training tiles (`train.teacher_channel_stats`) |
| Validation used only for map normalisation, threshold and diagnostics | `train.fit_map_quantiles`, `metrics.val_threshold` (95th percentile) |
| 256×256 tiles, stride 256, last tile aligned to the edge, 80 tiles per full image | `data.tile_grid` and `stitch_maps`, with `data.resize_scale: 1.0` |
| Image score = highest anomaly-map value across all tiles | `inference.aggregate` (`scoring.aggregation: max`) |
| S00/S10/S01/S11: Uniform(0.8, 1.2), one 50% gate, brightness before contrast, clipped to [0, 1], applied before normalisation, none at evaluation | `lighting.py`. Settings are in `configs/base.yaml` |
| Separate seed streams | Initialisation comes from `torch.manual_seed(seed)`. Crops, native jitter and the extra lighting draws each have their own numpy stream, so with the same seed S00 and S11 see identical crops and ImageNet images |
| Fixed EfficientAD conditions: 40k steps, batch 1, Adam 1e-4, wd 1e-5, LR ×0.1 at 95%, hard-loss quantile 0.999, Imagenette penalty, native AE jitter | `configs/base.yaml` → `efficientad`; `models/efficientad.py` |
| Reference autoencoder, 3 seeds × 10k steps | `models/ref_autoencoder.py`, `train.train_refae` |
| Test data untouched until choices are frozen | `freeze_protocol.py` + the hash checks in `evaluate.py --split test` |
| Primary metric: changed-light AUROC pooled over 5 conditions, equal weight per category | `metrics.run_metrics` (`auroc_shifted`), `report.primary_table` |
| Secondary: per-condition AUROC, AUPRC, recall and FPR at threshold, latency | `metrics.run_metrics`, `benchmark.py` |
| Paired scene-cluster bootstrap | `metrics.paired_scene_bootstrap`: resamples whole scenes, stratified by normal/anomalous, keeps every lighting view of a scene, paired across settings, mean over seeds |
| H1 / H2 | `report.hypothesis_verdicts` (H2 tolerance 0.02) |
| Run log, AUROC table, error figure for the report | `export_results.py` → `results/run_log.csv`, `results/auroc.csv`, `results/figures/` |

## Decisions to report honestly

* **EfficientAD is a re-implementation, not an Anomalib import.** The proposal and `study.json` say Anomalib. `models/efficientad.py` follows Anomalib's torch model and loads Anomalib's released `pretrained_teacher_small.pth`. The training loop is our own because the study needs things Anomalib's trainer doesn't easily allow: random-crop tiling, pre-drawn seed streams, and the extra jitter applied before the native pipeline. One small change: the autoencoder's final resize is computed from the teacher's output size so the two maps always align.
* **Native EfficientAD already jitters the autoencoder input** (a random choice of brightness, contrast or saturation, factor 0.8–1.2). S00 keeps that. Our extra adjustment is applied earlier, to the image seen by both branches.
* **Rice-only statistics are weak.** The rice public test set has 22 scenes, of which 7 are normal. The bootstrap intervals will be wide, and H2 may come out *inconclusive*.
* **The threshold comes from regular-light validation images only.** False-positive rates under changed light will be high. Report this as a finding.
