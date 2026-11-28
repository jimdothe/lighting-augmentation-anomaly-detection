"""Build the split/scene manifest, run integrity checks, and cache resized images."""
from __future__ import annotations

from pathlib import Path

from _common import base_parser, load

from lightad.data import (build_manifest, check_manifest, get_manifest, manifest_path,
                          manifest_summary)


def main():
    p = base_parser(__doc__)
    p.add_argument("--rebuild-manifest", action="store_true")
    args = p.parse_args()
    cfg = load(args)
    for cat in cfg["categories"]:
        mp = manifest_path(cfg, cat)
        if args.rebuild_manifest and mp.exists():
            mp.unlink()
        df = build_manifest(cfg["project"]["data_root"], cat, cfg["data"]["conditions"])
        problems = check_manifest(df)
        print(f"\n=== {cat} ===")
        print(manifest_summary(df).to_string())
        test = df[df["split"] == "test"]
        print(f"test scenes: {test['scene_id'].nunique()} "
              f"({test[test.label == 0].scene_id.nunique()} normal, "
              f"{test[test.label == 1].scene_id.nunique()} anomalous)")
        if problems:
            print("PROBLEMS:", *problems, sep="\n  ")
        else:
            print("Integrity checks passed.")
        df = get_manifest(cfg, cat)  # saves manifest to Drive and builds the cache
        print(f"Manifest: {mp}")
        print(f"Cache:    {Path(cfg['project']['cache_root']) / cat}")


if __name__ == "__main__":
    main()
