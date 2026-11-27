# Notebooks

Open these in Google Colab with a GPU runtime and run them in order. Every notebook starts with the same setup cell: it mounts Drive, clones or updates this repo in the team Shared drive, unzips `rice.zip` to local disk (skipping `test_private*`), and sets `MVTEC_AD2_ROOT`.

| Notebook | Purpose | Test data? |
| --- | --- | --- |
| `00_setup_and_data.ipynb` | Assets download, manifest and integrity checks (313 / 35 / 132 for rice), lighting audit figures | No |
| `01_pilot.ipynb` | 1,000-step EfficientAD and 500-step reference pilots → ms/step and GPU-hour forecast for the Walnuts decision | No |
| `02_train.ipynb` | All training runs from an editable `JOBS` list (resumes after disconnects), validation scores, run log | No |
| `03_freeze_and_test.ipynb` | Freeze the protocol, then score the public test set once; latency | **Yes, once** |
| `04_analysis.ipynb` | Tables, bootstrap CIs, H1/H2, figures, error analysis, export to `results/` | Reads scores |

The notebooks only call `scripts/*.py`, so the same steps run from a terminal. Commit notebooks without outputs.
