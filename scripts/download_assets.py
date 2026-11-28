"""Download the pretrained EfficientAD-S teacher and Imagenette (auxiliary data).

Everything is stored once under project.assets_root (in the working folder):
  efficientad_pretrained_weights.zip -> efficientad_pretrained_weights/pretrained_teacher_small.pth
  imagenette2-320.tgz                -> imagenette_train_<tile>.npy (one preprocessed array)
Re-running is a no-op when the files already exist.
"""
from __future__ import annotations

import shutil
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

from _common import base_parser, load

from lightad import imagenette

TEACHER_URLS = [
    "https://github.com/open-edge-platform/anomalib/releases/download/"
    "efficientad_pretrained_weights/efficientad_pretrained_weights.zip",
    "https://github.com/openvinotoolkit/anomalib/releases/download/"
    "efficientad_pretrained_weights/efficientad_pretrained_weights.zip",
]
IMAGENETTE_URL = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz"
TEACHER_FILE = "pretrained_teacher_small.pth"


def download(urls, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"Have {dest}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    last = None
    for url in urls:
        try:
            print(f"Downloading {url}")
            req = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
            tmp = dest.with_suffix(dest.suffix + ".part")
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f, length=1 << 20)
            tmp.replace(dest)
            print(f"Saved {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
            return
        except Exception as e:  # try next mirror
            last = e
            print(f"  failed: {e}")
    raise RuntimeError(f"Could not download {dest.name}: {last}")


def main():
    args = base_parser(__doc__).parse_args()
    cfg = load(args)
    drive = Path(cfg["project"]["drive_assets_root"])
    local = Path(cfg["project"]["assets_root"])

    # Teacher weights
    tzip = drive / "efficientad_pretrained_weights.zip"
    download(TEACHER_URLS, tzip)
    tdst = local / "efficientad_pretrained_weights" / TEACHER_FILE
    if not tdst.exists():
        tdst.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(tzip) as z:
            names = [n for n in z.namelist() if n.endswith(TEACHER_FILE)]
            if not names:
                raise RuntimeError(f"{TEACHER_FILE} not in {tzip}: {z.namelist()}")
            with z.open(names[0]) as src, open(tdst, "wb") as out:
                shutil.copyfileobj(src, out)
    print(f"Teacher weights: {tdst}")

    # Imagenette -> one preprocessed array (fast to read from Drive)
    itgz = drive / "imagenette2-320.tgz"
    iarr = imagenette.array_path(cfg)
    if not iarr.exists():
        download([IMAGENETTE_URL], itgz)
        print(f"Building {iarr} (one pass over the archive, ~5 min)...")
        imagenette.build_array(itgz, iarr, cfg["data"]["tile_size"])
    n = np.load(iarr, mmap_mode="r").shape[0]
    print(f"Imagenette train images: {n}  ({iarr})")


if __name__ == "__main__":
    main()
