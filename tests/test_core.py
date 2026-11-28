"""Fast unit tests (CPU, synthetic data; no training loop, no dataset needed).

Run from the repo root:  python -m pytest -q
The manifest test runs only when MVTEC_AD2_ROOT points at the extracted data.
"""
from __future__ import annotations

import ast
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from lightad import data, lighting, metrics, report  # noqa: E402
from lightad.config import config_hash, load_config  # noqa: E402
from lightad.models import EfficientAD, RefAutoencoder, load_teacher_weights  # noqa: E402
from lightad.models.efficientad import SmallPDN  # noqa: E402

CFG_PATH = REPO / "configs" / "base.yaml"


@pytest.fixture(scope="module")
def cfg():
    return load_config(CFG_PATH, ["project.data_root=/nonexistent"])


# ---------------------------------------------------------------- repo hygiene
def test_python_and_notebooks_parse():
    for p in list((REPO / "src").rglob("*.py")) + list((REPO / "scripts").glob("*.py")):
        ast.parse(p.read_text(), str(p))
    for nb in (REPO / "notebooks").glob("*.ipynb"):
        for c in json.loads(nb.read_text())["cells"]:
            assert not c.get("outputs"), f"{nb.name} has saved outputs"
            if c["cell_type"] == "code":
                lines = [(" " * (len(l) - len(l.lstrip())) + "pass") if l.lstrip().startswith("!") else l
                         for l in "".join(c["source"]).splitlines()]
                ast.parse("\n".join(lines), nb.name)


def test_base_config_matches_study_plan(cfg):
    study = json.loads((REPO / "configs" / "study.json").read_text())
    assert cfg["seeds"] == study["training"]["seeds"]
    assert [cfg["data"]["tile_size"]] * 2 == study["images"]["tile_size"]
    assert cfg["data"]["tile_stride"] == study["images"]["stride"]
    assert cfg["scoring"]["aggregation"] == "max"
    assert cfg["efficientad"]["train_steps"] == study["training"]["strong_baseline"]["steps"]
    assert cfg["efficientad"]["batch_size"] == study["training"]["strong_baseline"]["batch_size"]
    assert cfg["ref_autoencoder"]["train_steps"] == study["training"]["reference"]["steps"]
    aug = study["extra_augmentation"]
    assert [cfg["augmentation"]["low"], cfg["augmentation"]["high"]] == aug["independent_factor_range"]
    assert cfg["augmentation"]["apply_p"] == aug["shared_application_probability"]
    for s in ["S00", "S10", "S01", "S11"]:
        assert cfg["settings"][s] == aug[s]


def test_config_hash_ignores_runtime_and_paths(cfg):
    base = config_hash(cfg)
    assert config_hash(load_config(CFG_PATH, ["runtime.num_workers=8", "project.data_root=/x"])) == base
    assert config_hash(load_config(CFG_PATH, ["efficientad.train_steps=10", "project.data_root=/x"])) != base


def test_env_var_data_root(monkeypatch):
    monkeypatch.setenv("MVTEC_AD2_ROOT", "/some/where")
    assert load_config(CFG_PATH)["project"]["data_root"] == "/some/where"


def test_workdir_paths_are_generic(monkeypatch):
    monkeypatch.delenv("MVTEC_AD2_ROOT", raising=False)
    monkeypatch.delenv("LIGHTAD_WORKDIR", raising=False)
    monkeypatch.setattr("lightad.config._dotenv", lambda: {})
    p = load_config(CFG_PATH)["project"]
    assert p["workdir"] == str(REPO / "workspace")  # default: inside the repo, git-ignored
    assert p["data_root"] == str(REPO / "workspace" / "data" / "mvtec_ad_2")
    monkeypatch.setenv("LIGHTAD_WORKDIR", "/w")
    assert load_config(CFG_PATH)["project"]["output_root"] == "/w/outputs"
    p = load_config(CFG_PATH, ["project.workdir=/x", "project.cache_root=/fast/cache"])["project"]
    assert (p["output_root"], p["assets_root"], p["cache_root"]) == ("/x/outputs", "/x/assets", "/fast/cache")
    text = CFG_PATH.read_text() + "".join((REPO / "notebooks" / n).read_text()
                                          for n in os.listdir(REPO / "notebooks") if n.endswith(".ipynb"))
    assert "/Users/" not in text and "/home/" not in text  # no machine-specific paths
    assert "code.zip" not in text  # code comes from git, not a zip


# ---------------------------------------------------------------- models
def test_efficientad_shapes_and_loss():
    m = EfficientAD(384, 256)
    assert m.feat_size == 56
    x = torch.rand(2, 3, 256, 256)
    assert m.ae(x).shape == (2, 384, 56, 56)
    assert m.raw_maps(x).shape == (2, 2, 64, 64)
    losses = m.losses(x[:1], x[:1], x[1:])
    losses["loss"].backward()
    assert all(torch.isfinite(v) for v in losses.values())
    assert m.teacher.conv1.weight.grad is None  # teacher frozen
    m.train()
    assert not m.teacher.training


def test_teacher_loading_named_and_sequential(tmp_path):
    m, src = EfficientAD(384, 256), SmallPDN(384)
    seq = nn.Sequential(src.conv1, nn.ReLU(), src.avgpool1, src.conv2, nn.ReLU(), src.avgpool2,
                        src.conv3, nn.ReLU(), src.conv4)
    torch.save(seq.state_dict(), tmp_path / "seq.pth")
    load_teacher_weights(m.teacher, tmp_path / "seq.pth")
    assert torch.equal(m.teacher.conv4.weight, src.conv4.weight)
    torch.save(src.state_dict(), tmp_path / "named.pth")
    load_teacher_weights(m.teacher, tmp_path / "named.pth")


def test_ref_autoencoder_shapes():
    r = RefAutoencoder(64)
    x = torch.rand(2, 3, 256, 256)
    assert r(x).shape == x.shape
    assert r.raw_maps(x).shape == (2, 1, 64, 64)


# ---------------------------------------------------------------- tiling
def test_full_resolution_gives_80_edge_aligned_tiles():
    pos = data.tile_grid(2048, 2448, 256, 256)
    assert len(pos) == 80
    assert pos[-1] == (2048 - 256, 2448 - 256)


def test_stitch_and_scaled_size():
    arr = (np.random.rand(1024, 1224, 3) * 255).astype(np.uint8)
    tiles, pos = data.image_to_tiles(arr, 256, 256)
    assert tiles.shape == (20, 3, 256, 256)
    st = data.stitch_maps(np.ones((len(pos), 2, 64, 64)), pos, 1024, 1224)
    assert st.shape == (2, 256, 306) and np.allclose(st, 1)
    assert data.scaled_size(2448, 2048, 0.5) == (1224, 1024)
    assert data.scaled_size(2448, 2048, 1.0) == (2448, 2048)


# ---------------------------------------------------------------- lighting
def test_lighting_streams_and_gate():
    a = lighting.draw_photometric(50, 11, 0.8, 1.2)
    b = lighting.draw_photometric(50, 11, 0.8, 1.2)
    assert all(np.array_equal(a[k], b[k]) for k in a)
    assert a["aug_b"].min() >= 0.8 and a["aug_b"].max() <= 1.2
    img = torch.full((3, 8, 8), 0.5)
    # S00 / gate closed -> unchanged
    assert torch.equal(lighting.apply_photometric(img, 0.1, 1.2, 1.2, False, False, 0.5), img)
    assert torch.equal(lighting.apply_photometric(img, 0.9, 1.2, 1.2, True, True, 0.5), img)
    assert torch.allclose(lighting.apply_photometric(img, 0.1, 1.2, 1.0, True, False, 0.5), img * 1.2)
    bright = torch.full((3, 8, 8), 0.95)
    assert lighting.apply_photometric(bright, 0.1, 1.2, 1.0, True, False, 0.5).max() <= 1.0  # clipped


# ---------------------------------------------------------------- imagenette
def test_imagenette_array_and_gray(tmp_path):
    import io
    import tarfile

    from PIL import Image

    from lightad import imagenette
    tgz = tmp_path / "mini.tgz"
    with tarfile.open(tgz, "w:gz") as t:
        for name in ["imagenette2-320/train/n1/b.JPEG", "imagenette2-320/train/n1/a.JPEG",
                     "imagenette2-320/val/n1/c.JPEG"]:
            buf = io.BytesIO()
            Image.fromarray((np.random.rand(320, 400, 3) * 255).astype(np.uint8)).save(buf, "JPEG")
            info = tarfile.TarInfo(name)
            info.size = buf.tell()
            buf.seek(0)
            t.addfile(info, buf)
    out = tmp_path / "inet.npy"
    assert imagenette.build_array(tgz, out, 64) == 2  # val image skipped
    arr = np.load(out, mmap_mode="r")
    assert arr.shape == (2, 64, 64, 3) and arr.dtype == np.uint8
    rgb = (np.random.rand(16, 16, 3) * 255).astype(np.uint8)
    pil = np.asarray(Image.fromarray(rgb).convert("L").convert("RGB"))
    assert np.array_equal(imagenette.to_gray_rgb(rgb), pil)


# ---------------------------------------------------------------- metrics
def test_auroc_basics():
    assert metrics.auroc([0, 1], [0.1, 0.9]) == 1.0  # the team plan's sanity check
    assert abs(metrics.auroc([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]) - 0.75) < 1e-12
    assert metrics.auroc([0, 1], [0.5, 0.5]) == 0.5
    assert metrics.val_threshold(np.arange(101), 95) == 95.0


def _fake_manifest():
    rows = []
    for split, label, n_scenes, conds in [("val", 0, 35, ["regular"]),
                                          ("test", 0, 7, None), ("test", 1, 15, None)]:
        for i in range(n_scenes):
            for c in conds or ["regular", "overexposed", "underexposed", "shift_1", "shift_2", "shift_3"]:
                kind = "bad" if label else "good"
                rows.append(dict(category="rice", split=split, image=f"{split}/{kind}/{i:03d}_{c}.png",
                                 condition=c, scene_id=f"rice/{split}_{kind}_{i:03d}", label=label))
    return pd.DataFrame(rows)


def test_report_pipeline_on_synthetic_scores(cfg):
    man = _fake_manifest()
    rng = np.random.default_rng(0)
    test_rows, val_rows = [], []
    for model, setting, shift in [("refae", "REF", 0.2), ("efficientad", "S00", 0.5), ("efficientad", "S11", 1.5),
                                  ("efficientad", "S10", 0.6), ("efficientad", "S01", 0.6)]:
        for seed in cfg["seeds"]:
            for split, rows in (("test", test_rows), ("val", val_rows)):
                d = man[man.split == split].copy()
                d["score"] = rng.normal(size=len(d)) + shift * d["label"]
                d["model"], d["setting"], d["seed"], d["run"] = model, setting, seed, f"{model}_{setting}_seed{seed}"
                rows.append(d)
    test, val = pd.concat(test_rows), pd.concat(val_rows)
    c = {**cfg, "evaluation": {**cfg["evaluation"], "bootstrap_iters": 100}}
    per_run = report.per_run_table(test, val, c)
    assert len(per_run) == 15
    assert per_run["auroc_shifted"].between(0, 1).all()
    prim = report.primary_table(per_run)
    assert set(prim["setting"]) == {"REF", "S00", "S10", "S01", "S11"}
    boot = report.bootstrap_table(test, c)
    main = boot[(boot.comparison.str.startswith("Main")) & (boot.lighting == "shifted")].iloc[0]
    assert main["n_scenes"] == 22 and main["diff"] > 0 and main["diff_ci_low"] <= main["diff"] <= main["diff_ci_high"]
    verdicts = report.hypothesis_verdicts(boot, c)
    assert verdicts[0].startswith("**H1**")
    assert "|" in report.to_markdown(prim)


# ---------------------------------------------------------------- real data (optional)
@pytest.mark.skipif(not os.environ.get("MVTEC_AD2_ROOT")
                    or not (Path(os.environ.get("MVTEC_AD2_ROOT", "/nonexistent")) / "rice").is_dir(),
                    reason="MVTEC_AD2_ROOT with rice/ not available")
def test_rice_manifest_counts():
    man = data.build_manifest(os.environ["MVTEC_AD2_ROOT"], "rice")
    assert data.check_manifest(man) == []
    counts = man.groupby("split").size().to_dict()
    assert counts == {"train": 313, "val": 35, "test": 132}
    assert man[man.split == "test"].scene_id.nunique() == 22
