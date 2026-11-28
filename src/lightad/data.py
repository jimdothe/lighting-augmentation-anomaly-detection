"""Dataset manifest, resized image cache, and tiling/stitching.

Layout expected under data_root/<category>/ (official MVTec AD 2 structure):
    train/good/000_regular.png
    validation/good/000_regular.png
    test_public/good/000_<condition>.png
    test_public/bad/000_<condition>.png
    test_public/ground_truth/bad/000_<condition>_mask.png
test_private* folders are unlabeled and are never read by this code.
"""
from __future__ import annotations

import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

NAME_RE = re.compile(r"^(\d+)_(.+?)(_mask)?$")
SPLIT_SPECS = [  # (split name, folder, label)
    ("train", "train/good", 0),
    ("val", "validation/good", 0),
    ("test", "test_public/good", 0),
    ("test", "test_public/bad", 1),
]
MAP_STRIDE = 4  # anomaly maps are stored at 1/4 of the (resized) image resolution


# ---------------------------------------------------------------- manifest
def parse_stem(stem: str) -> tuple[str, str]:
    m = NAME_RE.match(stem)
    if not m:
        raise ValueError(f"Unexpected file name: {stem}")
    return m.group(1), m.group(2)


def build_manifest(data_root: str | Path, category: str,
                   conditions: list[str] | None = None) -> pd.DataFrame:
    root = Path(data_root) / category
    if not root.is_dir():
        hint = (" (set MVTEC_AD2_ROOT to the folder that contains the category folders, "
                "or pass --set project.data_root=/path; see .env.example)")
        raise FileNotFoundError(f"Category folder not found: {root}{hint}")
    rows = []
    for split, sub, label in SPLIT_SPECS:
        folder = root / sub
        if not folder.is_dir():
            raise FileNotFoundError(f"Missing folder: {folder}")
        kind = "bad" if label else "good"
        for p in sorted(folder.glob("*.png")):
            idx, cond = parse_stem(p.stem)
            mask = ""
            if label:
                mp = root / "test_public" / "ground_truth" / "bad" / f"{p.stem}_mask.png"
                mask = str(mp.relative_to(root)) if mp.exists() else ""
            rows.append(dict(
                category=category, split=split, image=str(p.relative_to(root)),
                condition=cond, scene_id=f"{category}/{split}_{kind}_{idx}",
                label=label, mask=mask,
            ))
    df = pd.DataFrame(rows)
    if conditions is not None:
        unknown = set(df["condition"]) - set(conditions)
        if unknown:
            raise ValueError(f"Unknown lighting conditions in {category}: {sorted(unknown)}")
    return df


def manifest_summary(df: pd.DataFrame) -> pd.DataFrame:
    return (df.groupby(["category", "split", "label", "condition"]).size()
              .unstack("condition", fill_value=0))


def check_manifest(df: pd.DataFrame) -> list[str]:
    """Return a list of problems (empty list = OK)."""
    problems = []
    if (df["split"] != "test").any() and (df.loc[df["split"] != "test", "condition"] != "regular").any():
        problems.append("train/val contain non-regular lighting images")
    test = df[df["split"] == "test"]
    per_scene = test.groupby("scene_id")["condition"].nunique()
    if (per_scene != per_scene.max()).any():
        problems.append("some test scenes are missing lighting views")
    bad = test[test["label"] == 1]
    if (bad["mask"] == "").any():
        problems.append(f"{(bad['mask'] == '').sum()} anomalous images have no mask")
    return problems


# ---------------------------------------------------------------- resized cache
def scaled_size(w: int, h: int, scale: float, multiple: int = 8) -> tuple[int, int]:
    nw = max(multiple, int(round(w * scale / multiple)) * multiple)
    nh = max(multiple, int(round(h * scale / multiple)) * multiple)
    return nw, nh


def cache_dir(cfg: dict, category: str) -> Path:
    s = cfg["data"]["resize_scale"]
    return Path(cfg["project"]["cache_root"]) / category / f"scale{s:g}"


def cached_path(cfg: dict, category: str, image_rel: str) -> Path:
    return (cache_dir(cfg, category) / image_rel).with_suffix(".npy")


def load_resized_rgb(path: str | Path, scale: float) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    size = scaled_size(*img.size, scale)
    if size != img.size:
        img = img.resize(size, Image.Resampling.BILINEAR)
    return np.asarray(img, dtype=np.uint8)


def load_resized_mask(path: str | Path, shape_hw: tuple[int, int]) -> np.ndarray:
    m = Image.open(path).convert("L").resize((shape_hw[1], shape_hw[0]), Image.Resampling.NEAREST)
    return (np.asarray(m) > 127).astype(np.uint8)


def _cache_one(src: Path, dst: Path, scale: float) -> None:
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    arr = load_resized_rgb(src, scale)
    tmp = dst.with_name(dst.name + ".tmp")
    with open(tmp, "wb") as f:
        np.save(f, arr)
    os.replace(tmp, dst)


def build_cache(cfg: dict, manifest: pd.DataFrame, splits=("train", "val", "test"),
                workers: int = 4) -> None:
    data_root = Path(cfg["project"]["data_root"])
    scale = cfg["data"]["resize_scale"]
    rows = manifest[manifest["split"].isin(splits)]
    jobs = [(data_root / r.category / r.image, cached_path(cfg, r.category, r.image))
            for r in rows.itertuples()]
    todo = [j for j in jobs if not j[1].exists()]
    if not todo:
        return
    print(f"Caching {len(todo)} images at scale {scale} -> {cache_dir(cfg, rows['category'].iloc[0])}")
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(lambda j: _cache_one(j[0], j[1], scale), todo))


def manifest_path(cfg: dict, category: str) -> Path:
    return Path(cfg["project"]["output_root"]) / "manifests" / f"{category}_manifest.csv"


def get_manifest(cfg: dict, category: str, build_cache_for=("train", "val", "test")) -> pd.DataFrame:
    """Build (or load) the manifest and make sure the resized cache exists."""
    mp = manifest_path(cfg, category)
    if mp.exists():
        df = pd.read_csv(mp, keep_default_na=False)
    else:
        df = build_manifest(cfg["project"]["data_root"], category, cfg["data"]["conditions"])
        mp.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(mp, index=False)
    if build_cache_for:
        build_cache(cfg, df, splits=build_cache_for)
    return df


def load_cached(cfg: dict, category: str, image_rel: str, mmap: bool = False) -> np.ndarray:
    return np.load(cached_path(cfg, category, image_rel), mmap_mode="r" if mmap else None)


# ---------------------------------------------------------------- tiling
def tile_positions(length: int, tile: int, stride: int) -> list[int]:
    if length <= tile:
        return [0]
    pos = list(range(0, length - tile + 1, stride))
    if pos[-1] != length - tile:
        pos.append(length - tile)
    return pos


def tile_grid(h: int, w: int, tile: int, stride: int) -> list[tuple[int, int]]:
    if tile % MAP_STRIDE or stride % MAP_STRIDE:
        raise ValueError("tile_size and tile_stride must be multiples of 4")
    return [(y, x) for y in tile_positions(h, tile, stride) for x in tile_positions(w, tile, stride)]


def to_tensor(arr_hwc_uint8: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(arr_hwc_uint8)).permute(2, 0, 1).float().div_(255.0)


def image_to_tiles(arr: np.ndarray, tile: int, stride: int):
    """uint8 HxWx3 -> float tensor (N,3,tile,tile) in [0,1] plus (y,x) positions."""
    h, w = arr.shape[:2]
    pos = tile_grid(h, w, tile, stride)
    tiles = np.stack([arr[y:y + tile, x:x + tile] for y, x in pos])
    t = torch.from_numpy(tiles).permute(0, 3, 1, 2).float().div_(255.0)
    return t, pos


def stitch_maps(tile_maps: np.ndarray, positions, h: int, w: int) -> np.ndarray:
    """(N,C,t/4,t/4) tile maps -> (C,H/4,W/4) map; overlapping regions are averaged."""
    n, c, th, tw = tile_maps.shape
    H, W = h // MAP_STRIDE, w // MAP_STRIDE
    canvas = np.zeros((c, H, W), dtype=np.float64)
    count = np.zeros((1, H, W), dtype=np.float64)
    for m, (y, x) in zip(tile_maps, positions):
        yy, xx = y // MAP_STRIDE, x // MAP_STRIDE
        canvas[:, yy:yy + th, xx:xx + tw] += m
        count[:, yy:yy + th, xx:xx + tw] += 1
    return (canvas / np.maximum(count, 1)).astype(np.float32)
