"""Data audit figures: lighting statistics and an augmentation preview.

* lighting_stats.csv / .png : grayscale mean and std per split and condition.
  Test images are only included with --include_test (no labels or scores are
  used, but keep test access deliberate and documented).
* augmentation_preview.png : one training crop under the extreme brightness /
  contrast factors and under eight sampled S11 draws.
Outputs: <output_root>/inspect/
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from _common import base_parser, load  # noqa: E402

from lightad import lighting  # noqa: E402
from lightad.data import get_manifest, load_cached, to_tensor  # noqa: E402


def lighting_stats(cfg, cat, manifest, include_test):
    rows = []
    splits = ["train", "val"] + (["test"] if include_test else [])
    for r in manifest[manifest["split"].isin(splits)].itertuples():
        g = load_cached(cfg, cat, r.image, mmap=True)[::4, ::4].astype(np.float32).mean(axis=2)
        rows.append({"category": cat, "split": r.split, "condition": r.condition, "label": r.label,
                     "gray_mean": float(g.mean()), "gray_std": float(g.std())})
    return pd.DataFrame(rows)


def main():
    p = base_parser(__doc__)
    p.add_argument("--include_test", action="store_true")
    p.add_argument("--seed", type=int, default=11)
    args = p.parse_args()
    cfg = load(args)
    out = Path(cfg["project"]["output_root"]) / "inspect"
    out.mkdir(parents=True, exist_ok=True)
    a = cfg["augmentation"]
    all_stats = []
    for cat in cfg["categories"]:
        manifest = get_manifest(cfg, cat, build_cache_for=("train", "val") + (("test",) if args.include_test else ()))
        st = lighting_stats(cfg, cat, manifest, args.include_test)
        all_stats.append(st)
        ref = st[(st["split"] == "train")]["gray_mean"].mean()
        summ = st.groupby(["split", "condition"])[["gray_mean", "gray_std"]].mean()
        summ["brightness_ratio_vs_train"] = summ["gray_mean"] / ref
        print(f"\n=== {cat} ===\n{summ.round(3).to_string()}")
        print(f"Augmentation brightness range: [{a['low']}, {a['high']}]")

        fig, ax = plt.subplots(figsize=(9, 4))
        groups = [(k, g["gray_mean"].values) for k, g in st.groupby(["split", "condition"])]
        ax.boxplot([v for _, v in groups])
        ax.set_xticks(range(1, len(groups) + 1), [f"{s}\n{c}" for (s, c), _ in groups], fontsize=7)
        for f in (a["low"], a["high"]):
            ax.axhline(ref * f, color="red", ls="--", lw=0.8)
        ax.set_ylabel("mean gray level")
        ax.set_title(f"{cat}: image brightness by condition (red = train mean x aug range)")
        fig.tight_layout()
        fig.savefig(out / f"lighting_stats_{cat}.png", dpi=130)
        plt.close(fig)

        # augmentation preview
        rel = manifest.loc[manifest["split"] == "train", "image"].iloc[0]
        arr = load_cached(cfg, cat, rel)
        t = cfg["data"]["tile_size"]
        y, x = (arr.shape[0] - t) // 2, (arr.shape[1] - t) // 2
        img = to_tensor(arr[y:y + t, x:x + t])
        fixed = [("original", 1, 1, False, False), (f"brightness {a['low']}", a["low"], 1, True, False),
                 (f"brightness {a['high']}", a["high"], 1, True, False), (f"contrast {a['low']}", 1, a["low"], False, True),
                 (f"contrast {a['high']}", 1, a["high"], False, True)]
        draws = lighting.draw_photometric(8, args.seed, a["low"], a["high"])
        fig, axes = plt.subplots(2, 7, figsize=(17, 5.4))
        for ax, (name, b, c, ub, uc) in zip(axes[0], fixed):
            ax.imshow(lighting.apply_photometric(img, 0.0, b, c, ub, uc, 1.0).permute(1, 2, 0).numpy())
            ax.set_title(name, fontsize=9)
        for i, ax in enumerate(list(axes[0][5:]) + list(axes[1][:6])):
            if i >= 8:
                break
            g, b, c = draws["aug_gate"][i], draws["aug_b"][i], draws["aug_c"][i]
            applied = g < a["apply_p"]
            ax.imshow(lighting.apply_photometric(img, g, b, c, True, True, a["apply_p"]).permute(1, 2, 0).numpy())
            ax.set_title(f"S11 draw {i}: " + (f"b={b:.2f} c={c:.2f}" if applied else "not applied"), fontsize=8)
        for ax in axes.ravel():
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(out / f"augmentation_preview_{cat}.png", dpi=110)
        plt.close(fig)
    pd.concat(all_stats).to_csv(out / "lighting_stats.csv", index=False)
    print(f"\nFigures in {out}")


if __name__ == "__main__":
    main()
