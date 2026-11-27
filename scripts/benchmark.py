"""Inference cost: preprocessing vs. forward time per image, after warm-up, GPU synchronised.

Uses validation (normal) images, so it can run before the protocol is frozen.
By default benchmarks the first seed of every model/setting per category.
Writes <output_root>/benchmarks/<category>_<run>.json (flat, one record per run).
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from _common import base_parser, iter_run_dirs, load

from lightad.data import get_manifest, image_to_tiles, load_resized_rgb, stitch_maps
from lightad.inference import aggregate, load_scorer
from lightad.utils import env_info, get_device, sync, write_json


def bench_run(run_dir: Path, cfg: dict, device, n_images: int, warmup: int) -> dict:
    sc = load_scorer(run_dir, cfg, device)
    m, c = sc.meta, sc.cfg
    manifest = get_manifest(c, m["category"], build_cache_for=())
    paths = [Path(c["project"]["data_root"]) / m["category"] / r
             for r in manifest.loc[manifest["split"] == "val", "image"]][: n_images + warmup]
    scale, tile, stride = c["data"]["resize_scale"], c["data"]["tile_size"], c["data"]["tile_stride"]
    pre, fwd, post, n_tiles = [], [], [], 0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad():
        for i, pth in enumerate(paths):
            sync(device)
            t0 = time.perf_counter()
            arr = load_resized_rgb(pth, scale)                       # decode + resize
            tiles, pos = image_to_tiles(arr, tile, stride)
            tiles = tiles.to(device)
            sync(device)
            t1 = time.perf_counter()
            outs = [sc.model.raw_maps(tiles[j:j + sc.batch]) for j in range(0, len(tiles), sc.batch)]
            sync(device)
            t2 = time.perf_counter()
            raw = stitch_maps(torch.cat(outs).float().cpu().numpy(), pos, arr.shape[0], arr.shape[1])
            aggregate(np.asarray(sc.model.combine(raw)), sc.agg)
            t3 = time.perf_counter()
            if i >= warmup:
                pre.append(t1 - t0)
                fwd.append(t2 - t1)
                post.append(t3 - t2)
                n_tiles = len(tiles)
    env = env_info(device)
    ms = lambda v: float(np.mean(v) * 1000)  # noqa: E731
    return {
        "category": m["category"], "model": m["model"], "setting": m["setting"], "seed": m["seed"],
        "n_images": len(fwd), "tiles_per_image": n_tiles, "infer_batch_size": sc.batch,
        "resize_scale": scale, "preprocess_ms": ms(pre), "forward_ms": ms(fwd),
        "forward_ms_std": float(np.std(fwd) * 1000), "forward_ms_per_tile": ms(fwd) / max(n_tiles, 1),
        "postprocess_ms": ms(post), "total_ms": ms(pre) + ms(fwd) + ms(post),
        "peak_infer_memory_gb": (torch.cuda.max_memory_allocated(device) / 1024**3) if device.type == "cuda" else None,
        "n_params": sum(p.numel() for p in sc.model.parameters()),
        "gpu": env.get("gpu"), "torch": env.get("torch"), "cuda": env.get("cuda"),
    }


def main():
    p = base_parser(__doc__)
    p.add_argument("--run_dir", nargs="*", default=None)
    p.add_argument("--tag", default=None)
    p.add_argument("--all_seeds", action="store_true")
    p.add_argument("--n_images", type=int, default=25)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--device", default=None)
    args = p.parse_args()
    cfg = load(args)
    device = get_device(args.device)
    if args.run_dir:
        rds = [Path(r) for r in args.run_dir]
    else:
        rds = [r for r in iter_run_dirs(cfg, args.tag) if (r / "model_final.pt").exists()]
        if not args.all_seeds:
            first = {}
            for r in rds:
                key = (r.parent.name, r.name.rsplit("_seed", 1)[0])
                first.setdefault(key, r)
            rds = list(first.values())
    out = Path(cfg["project"]["output_root"]) / ("benchmarks" if not args.tag else f"benchmarks_{args.tag}")
    for rd in rds:
        rec = bench_run(rd, cfg, device, args.n_images, args.warmup)
        write_json(rec, out / f"{rd.parent.name}_{rd.name}.json")
        print(f"{rd.parent.name}/{rd.name}: preprocess {rec['preprocess_ms']:.1f} ms | "
              f"forward {rec['forward_ms']:.1f} ms ({rec['tiles_per_image']} tiles) | "
              f"total {rec['total_ms']:.1f} ms")


if __name__ == "__main__":
    main()
