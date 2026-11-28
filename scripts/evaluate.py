"""Score validation and/or public-test images for finished runs.

Writes <run_dir>/scores_val.csv and <run_dir>/scores_test.csv with one row per
image: image, category, split, condition, scene_id, label, score, model, setting, seed, run.

Test scoring is refused until the protocol has been frozen
(scripts/freeze_protocol.py) and the run's model file matches the frozen record.

Examples
  python scripts/evaluate.py --split val                 # every finished run
  python scripts/evaluate.py --split test                # after freezing
  python scripts/evaluate.py --split val --tag pilot
  python scripts/evaluate.py --split val --run_dir <output_root>/runs/rice/efficientad_S00_seed11
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from _common import base_parser, iter_run_dirs, load

from lightad.data import get_manifest, load_cached
from lightad.inference import aggregate, load_scorer
from lightad.utils import frozen_protocol_path, get_device, read_json, sha256_file


def check_frozen(cfg: dict, run_dir: Path) -> None:
    fp = frozen_protocol_path(cfg)
    if not fp.exists():
        raise SystemExit("Protocol not frozen. Run scripts/freeze_protocol.py before test evaluation.")
    frozen = read_json(fp)
    relative = run_dir.resolve().relative_to(Path(cfg["project"]["output_root"]).resolve())
    # A handoff may include a freeze created on another operating system.
    records = {key.replace("\\", "/"): value for key, value in frozen["runs"].items()}
    rec = records.get(relative.as_posix())
    if rec is None:
        raise SystemExit(f"{run_dir} is not in the frozen protocol; re-freeze deliberately if it should be.")
    if sha256_file(run_dir / "model_final.pt") != rec["sha256"]:
        raise SystemExit(f"{run_dir}/model_final.pt changed after the protocol was frozen.")


def evaluate_run(run_dir: Path, cfg: dict, split: str, device, overwrite: bool, save_maps: bool):
    out = run_dir / f"scores_{split}.csv"
    if out.exists() and not overwrite:
        print(f"skip (exists): {out}")
        return
    if split == "test":
        check_frozen(cfg, run_dir)
    scorer = load_scorer(run_dir, cfg, device)
    m = scorer.meta
    manifest = get_manifest(scorer.cfg, m["category"], build_cache_for=(split,))
    rows = manifest[manifest["split"] == split]
    maps_dir = run_dir / f"maps_{split}"
    if save_maps:
        maps_dir.mkdir(exist_ok=True)
    scores = []
    for r in tqdm(rows.itertuples(), total=len(rows), desc=f"{run_dir.name} [{split}]"):
        arr = load_cached(scorer.cfg, m["category"], r.image)
        amap = scorer.anomaly_map(arr)
        scores.append(aggregate(amap, scorer.agg))
        if save_maps:
            name = str(Path(r.image).with_suffix("")).replace("/", "__") + ".npy"
            np.save(maps_dir / name, amap.astype(np.float16))
    df = rows[["image", "category", "split", "condition", "scene_id", "label"]].copy()
    df["score"] = scores
    df["model"], df["setting"], df["seed"], df["run"] = m["model"], m["setting"], m["seed"], run_dir.name
    df.to_csv(out, index=False)
    print(f"wrote {out}  (mean score {np.mean(scores):.4f})")


def main():
    p = base_parser(__doc__)
    p.add_argument("--split", choices=["val", "test", "both"], default="val")
    p.add_argument("--run_dir", nargs="*", default=None, help="default: all finished runs")
    p.add_argument("--tag", default=None)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--save_maps", action="store_true", help="store float16 anomaly maps (large)")
    p.add_argument("--device", default=None)
    args = p.parse_args()
    cfg = load(args)
    device = get_device(args.device)
    run_dirs = [Path(r) for r in args.run_dir] if args.run_dir else iter_run_dirs(cfg, args.tag)
    run_dirs = [r for r in run_dirs if (r / "model_final.pt").exists()]
    if not run_dirs:
        raise SystemExit("No finished runs found.")
    splits = ["val", "test"] if args.split == "both" else [args.split]
    for rd in run_dirs:
        for split in splits:
            evaluate_run(rd, cfg, split, device, args.overwrite, args.save_maps)


if __name__ == "__main__":
    main()
