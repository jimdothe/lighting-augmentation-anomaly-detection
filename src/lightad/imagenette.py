"""Imagenette auxiliary images for the EfficientAD penalty loss, stored as one array.

The ~9.5k training JPEGs are resized to 2*tile, center-cropped to tile, and
saved once as a single uint8 .npy (about 1.9 GB for tile 256). One big file
reads far faster from Google Drive than thousands of small JPEGs.
Grayscale (applied to 30% of draws at training time) uses PIL's exact "L"
formula, which commutes with resizing order here because it is per-pixel.
"""
from __future__ import annotations

import io
import tarfile
from pathlib import Path

import numpy as np
from PIL import Image


def array_path(cfg: dict) -> Path:
    t = cfg["data"]["tile_size"]
    return Path(cfg["project"]["assets_root"]) / f"imagenette_train_{t}.npy"


def preprocess(img: Image.Image, tile: int) -> np.ndarray:
    """Resize to (2t, 2t), center-crop t x t -> uint8 HxWx3 (matches the original pipeline)."""
    img = img.convert("RGB").resize((2 * tile, 2 * tile), Image.Resampling.BILINEAR)
    off = tile // 2
    return np.asarray(img, dtype=np.uint8)[off:off + tile, off:off + tile]


def to_gray_rgb(arr: np.ndarray) -> np.ndarray:
    """PIL convert('L') then back to RGB, on a uint8 HxWx3 array."""
    a = arr.astype(np.uint32)
    gray = ((a[..., 0] * 19595 + a[..., 1] * 38470 + a[..., 2] * 7471 + 0x8000) >> 16).astype(np.uint8)
    return np.repeat(gray[..., None], 3, axis=2)


def build_array(tgz_path: str | Path, out_path: str | Path, tile: int) -> int:
    """Stream the Imagenette .tgz once (no extraction) and write the training images array."""
    out_path = Path(out_path)
    images: dict[str, np.ndarray] = {}
    with tarfile.open(tgz_path, mode="r|gz") as t:
        for m in t:
            if not (m.isfile() and "/train/" in m.name and m.name.endswith(".JPEG")):
                continue
            data = t.extractfile(m).read()
            images[m.name] = preprocess(Image.open(io.BytesIO(data)), tile)
            if len(images) % 2000 == 0:
                print(f"  {len(images)} images...")
    if not images:
        raise RuntimeError(f"No training JPEGs found in {tgz_path}")
    names = sorted(images)  # deterministic order regardless of archive order
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".tmp.npy")
    arr = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=(len(names), tile, tile, 3))
    for i, n in enumerate(names):
        arr[i] = images[n]
    arr.flush()
    del arr
    tmp.replace(out_path)
    return len(names)
