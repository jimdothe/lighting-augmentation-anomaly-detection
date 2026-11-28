# Effects of Lighting Augmentation on Industrial Anomaly Detection

DATA 255, Team 1, Fall 2026.

We will study whether additional brightness and contrast augmentation helps
EfficientAD detect defects under changed lighting while preserving performance
under regular lighting. We start with Rice from MVTec AD 2. On November 25,
Member 2 uses the pilot timing to decide whether to add Walnuts.

## Start with your role

| Your role | Your first task |
| --- | --- |
| [Member 1 — data, reference model and slides](docs/team.md#member-1) | Build the Rice loader and show Member 2 that one image yields 80 tiles. |
| [Member 2 — EfficientAD training and code](docs/team.md#member-2) | Set up stock EfficientAD-S for the Rice pilot while the loader is being built. |
| [Member 3 — lighting and final report](docs/team.md#member-3) | Write the lighting function and show Member 2 what it does to one tile. |
| [Member 4 — evaluation and figures](docs/team.md#member-4) | Build the scorer and check it on two example scores while the models are being trained. |

[See the six team deadlines and what must be ready at each one.](docs/team.md#six-team-handoffs)

## Current status

The group project is confirmed. The full pipeline is implemented and runs on Colab:
data preparation, the reference autoencoder, EfficientAD-S for all four settings,
a frozen evaluation protocol, the scene bootstrap, latency and error analysis.
No model has been trained yet; the 1,000-step pilot (`notebooks/01_pilot.ipynb`)
comes next. Dependency versions will be recorded after the pilot establishes a
working environment.

## Run the pipeline

The code runs straight from this Git repository. Every path comes from one working folder
(`project.workdir` in `configs/base.yaml`), so the same code runs on Colab, a lab machine or a
laptop without edits.

| Where | Working folder | Code comes from |
|---|---|---|
| Google Colab | `My Drive/DATA255_lighting/` | the notebook setup cell clones this repo into `DATA255_lighting/code/` |
| Lab machine / laptop | `$LIGHTAD_WORKDIR`, default `<repo>/workspace/` (git-ignored) | your local clone |

### A. Google Colab (recommended: T4 GPU)

**One-time setup**

1. **Data.** Get `rice.zip` (see [Getting the data](#getting-the-data)). Optionally make a smaller
   copy without the unlabeled `test_private*` folders:
   ```bash
   bash scripts/make_slim_zip.sh "<folder containing rice>" rice     # -> rice_slim.zip
   ```
   In Google Drive, create `My Drive/DATA255_lighting/data/` and upload `rice_slim.zip`
   (or `rice.zip`) into it.
2. **GitHub token (private repo only).** On GitHub: *Settings → Developer settings → Personal
   access tokens → Fine-grained tokens → Generate new token*. Select **only this repository**
   with *Repository permissions → Contents: Read-only*. Copy the token.
3. **Colab secret.** Open any Colab notebook, click the 🔑 **Secrets** icon in the left bar,
   add a secret named `GITHUB_TOKEN` with the token as its value, and turn on **Notebook access**.
   The setup cell uses it only for `git clone`/`git fetch`; it is never saved or printed.

**Every session**

4. In Colab: *File → Open notebook → GitHub*, tick *Include private repos*, pick this repo and
   `notebooks/00_setup_and_data.ipynb` (or upload the file from your clone). After the first run
   you can also open the notebooks from `My Drive/DATA255_lighting/code/notebooks/`.
5. *Runtime → Change runtime type → T4 GPU*.
6. In the **setup cell** (first code cell), check the three settings at the top:
   ```python
   REPO_URL     = 'https://github.com/<owner>/<repo>.git'
   BRANCH       = 'main'               # or the branch you are testing
   DRIVE_FOLDER = 'DATA255_lighting'
   ```
7. *Runtime → Run all*. The setup cell mounts Drive, clones the repo (later sessions pull new
   commits), unzips the data once, and points every script at the Drive folder. The second cell
   downloads the teacher weights and Imagenette, builds the image cache (first time only, about
   20–30 min in total), and copies the cache to Colab's local disk for fast training.
8. Run the notebooks in order:

   | Notebook | What it does | Expected result |
   |---|---|---|
   | `00_setup_and_data` | Setup, manifest, integrity checks, data-audit figures | 313 train, 35 val, 132 test images; 22 test scenes |
   | `01_pilot` | 1,000-step timing run (excluded from analysis) | ms/step and a forecast of total GPU hours |
   | `02_train` | Training runs listed in `JOBS`; resumes after a disconnect | `model_final.pt` per run under `outputs/runs/` |
   | `03_freeze_and_test` | Freezes the protocol once, then scores the test set | `scores_test.csv` per run |
   | `04_analysis` | Tables, bootstrap, H1/H2 verdicts, figures, export to `results/` | `results/*.csv`, `results/figures/` |

   In `02_train`, training should log about **20–100 ms/step** on a T4. Several seconds per step
   means the cache is being read from Drive: re-run the second cell with `FAST_LOCAL_COPY` on.
   If Colab disconnects, re-run the notebook; runs resume from their last checkpoint (every
   2,000 steps) and finished runs are skipped.

**Updating the code:** push to GitHub, then re-run the setup cell. It fast-forwards the Drive
clone to `BRANCH`. To test a branch before merging, set `BRANCH = '<branch name>'`.

### B. Lab machine or laptop (NVIDIA GPU)

```bash
git clone https://github.com/<owner>/<repo>.git
cd <repo>
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env      # optional: set LIGHTAD_WORKDIR and/or MVTEC_AD2_ROOT
python -m pytest -q       # quick unit tests (CPU, no data needed)
```

Then either open the same notebooks in Jupyter from the `notebooks/` folder (the setup cell
detects that it is not on Colab), or run the scripts directly:

```bash
python scripts/download_assets.py
python scripts/prepare_data.py
python scripts/train.py --model refae --seed 11 22 33
python scripts/train.py --model efficientad --setting S00 --seed 11 22 33
python scripts/train.py --model efficientad --setting S11 --seed 11 22 33
python scripts/evaluate.py --split val
python scripts/status.py
```

Put `rice.zip` in `<workdir>/data/` (the notebook unzips it) or set `MVTEC_AD2_ROOT` to an
extracted folder that contains `rice/`. Any path can also be changed per command, for example
`--set project.workdir=/scratch/lightad`.

### C. Contributing changes

```bash
git checkout -b feat/<short-name>
# edit, then
python -m pytest -q
git add -A && git commit -m "<what changed>"
git push -u origin feat/<short-name>
```

Open a pull request, test the branch on Colab (`BRANCH = 'feat/<short-name>'`), and merge into
`main` once it runs. Never commit data, `.env`, weights (`*.pt`) or `outputs/`; `.gitignore`
already excludes them.

See the [code guide](docs/code_guide.md) for the folder layout, Colab details and how each part
maps to the proposal.

## Study

| Part | Planned approach |
| --- | --- |
| Reference baseline | Small convolutional autoencoder trained on normal images |
| Strong baseline | EfficientAD-S following Anomalib's model, with Anomalib's pretrained teacher ([why not Anomalib's trainer](docs/code_guide.md#decisions-to-report-honestly)) |
| Investigation | Extra brightness and contrast augmentation during training |
| Main comparison | Combined augmentation (S11) versus original EfficientAD (S00) |
| Ablations | Remove brightness (S01) or contrast (S10) from the combined setting |
| Seeds | 11, 22 and 33, paired across settings |
| Primary metric | Image AUROC pooled over changed lighting for Rice. If Walnuts is added, report each category and their equal-weight average. |

Preserve official splits. Use normal validation data for calibration and
thresholds, and freeze choices before final test evaluation. Keep lighting views
of each physical scene together when estimating uncertainty.

The full plan has 30 training runs across Rice and Walnuts. The Rice-only minimum
has 15. The proposed compute budget is an allocation, not a measured runtime;
the 1,000-step pilot will determine feasibility.

## Repository layout

- `docs/proposal.pdf`: proposal for team review and course submission.
- `docs/proposal.docx`: editable version of the same proposal.
- [Team plan](docs/team.md) with one owner per task and six dated handoffs.
- `docs/references.md`: dataset, paper, implementation and pretrained-model sources.
- `docs/assistance.md`: record of material AI assistance.
- `docs/code_guide.md`: code layout, Colab workflow and proposal-to-code map.
- `docs/protocol.md`: frozen evaluation rules and the decisions/deviations log.
- `docs/dataset_card.md`: dataset counts, scene grouping, license and provenance.
- `configs/study.json`: planned settings (human-readable plan).
- `configs/base.yaml`: executable config used by the code; tests check it agrees with `study.json`.
- `scripts/`: command-line steps (prepare, train, evaluate, freeze, analyze, export).
- `tests/`: fast unit tests.
- `data/README.md`: download instructions and dataset location convention.
- `notebooks/`: future data, training and evaluation notebooks.
- `src/`: future reusable helpers for those notebooks.
- `results/`: small result summaries and figures after experiments run.

## Getting the data

For the Rice pilot, open **DATA 255 DL Group Project** in Google Drive and download `rice.zip`. The [full Hugging Face download](https://huggingface.co/datasets/yuxinjiang11/AnomVerse/resolve/47809f7e8f0ec9991cc03083aeeba82d83cd3abf/mvtec_ad_2.zip?download=true) also includes Walnuts.
Follow the [setup instructions](data/README.md). Locally, copy `.env.example` to `.env` and set
`MVTEC_AD2_ROOT` to the extracted dataset root (or put `rice.zip` in `<workdir>/data/` and let the
notebook unpack it). The scripts read `.env` themselves.

Do not copy the dataset into a tracked directory or commit local `.env` files.

## Team workflow

Implement each component on a separate branch and review changes through pull
requests. Keep notebook output concise. Commit the run log and small summaries
in `results/`. Store checkpoints and full score files outside Git and record
where teammates can access them.

Every member contributes a short write-up, reviews another member’s work and
presents their part. Member 1 independently reproduces a Rice score for Member
3’s final report. The team package is due internally December 9. Member 2
confirms the Canvas upload by the official December 16 final report deadline.

## Data license and attribution

MVTec AD 2 is licensed under CC BY-NC-SA 4.0. Follow its attribution,
noncommercial and share-alike terms. The dataset is not distributed in this
repository. Credit reused software, pretrained models and auxiliary data under
their respective terms; see [docs/references.md](docs/references.md).
