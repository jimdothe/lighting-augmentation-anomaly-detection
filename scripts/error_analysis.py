"""Error analysis on the public test set (run only after the protocol is frozen).

For each category and setting (one seed): counts false positives / false
negatives per lighting condition at the validation threshold and renders the
worst examples (image, ground-truth mask, anomaly map).
Outputs: <output_root>/analysis/errors/
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from _common import base_parser, load  # noqa: E402

from lightad.data import load_cached, load_resized_mask  # noqa: E402
from lightad.inference import load_scorer  # noqa: E402
from lightad.metrics import val_threshold  # noqa: E402
from lightad.utils import get_device, run_dir_for  # noqa: E402


def render(examples: pd.DataFrame, scorer, cfg, cat, title, path: Path):
    if examples.empty:
        return
    n = len(examples)
    fig, axes = plt.subplots(n, 3, figsize=(11, 3.2 * n), squeeze=False)
    data_root = Path(cfg["project"]["data_root"]) / cat
    for ax_row, r in zip(axes, examples.itertuples()):
        arr = load_cached(scorer.cfg, cat, r.image)
        amap = scorer.anomaly_map(arr)
        ax_row[0].imshow(arr)
        ax_row[0].set_title(f"{r.condition} | label {r.label} | score {r.score:.3f}", fontsize=9)
        if r.label == 1 and getattr(r, "mask", ""):
            ax_row[1].imshow(load_resized_mask(data_root / r.mask, arr.shape[:2]), cmap="gray")
        else:
            ax_row[1].imshow(np.zeros(arr.shape[:2]), cmap="gray", vmin=0, vmax=1)
        ax_row[1].set_title("ground truth", fontsize=9)
        ax_row[2].imshow(arr)
        ax_row[2].imshow(np.kron(amap, np.ones((4, 4))), cmap="jet", alpha=0.45)
        ax_row[2].set_title(f"anomaly map (max {amap.max():.3f})", fontsize=9)
        for a in ax_row:
            a.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    p = base_parser(__doc__)
    p.add_argument("--settings", nargs="*", default=["S00", "S11"])
    p.add_argument("--model", default="efficientad")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--top_k", type=int, default=4)
    p.add_argument("--device", default=None)
    args = p.parse_args()
    cfg = load(args)
    device = get_device(args.device)
    seed = args.seed or cfg["seeds"][0]
    out = Path(cfg["project"]["output_root"]) / "analysis" / "errors"
    out.mkdir(parents=True, exist_ok=True)
    counts = []
    for cat in cfg["categories"]:
        manifest = pd.read_csv(Path(cfg["project"]["output_root"]) / "manifests" / f"{cat}_manifest.csv",
                               keep_default_na=False)
        for setting in args.settings:
            rd = run_dir_for(cfg, cat, args.model, setting, seed)
            if not (rd / "scores_test.csv").exists():
                print(f"skip {rd.name}: no test scores")
                continue
            test = pd.read_csv(rd / "scores_test.csv").merge(manifest[["image", "mask"]], on="image")
            val = pd.read_csv(rd / "scores_val.csv")
            thr = val_threshold(val["score"], cfg["evaluation"]["threshold_percentile"])
            test["pred"] = test["score"] > thr
            fp = test[(test["label"] == 0) & test["pred"]].sort_values("score", ascending=False)
            fn = test[(test["label"] == 1) & ~test["pred"]].sort_values("score")
            for cond, g in test.groupby("condition"):
                counts.append({"category": cat, "setting": setting, "seed": seed, "condition": cond,
                               "n_normal": int((g.label == 0).sum()), "false_pos": int(((g.label == 0) & g.pred).sum()),
                               "n_anomalous": int((g.label == 1).sum()),
                               "false_neg": int(((g.label == 1) & ~g.pred).sum()), "threshold": thr})
            scorer = load_scorer(rd, cfg, device)
            render(fp.head(args.top_k), scorer, cfg, cat, f"{cat} {setting} seed {seed}: highest-scoring false positives",
                   out / f"{cat}_{setting}_seed{seed}_false_positives.png")
            render(fn.head(args.top_k), scorer, cfg, cat, f"{cat} {setting} seed {seed}: lowest-scoring false negatives",
                   out / f"{cat}_{setting}_seed{seed}_false_negatives.png")
            print(f"{cat} {setting}: {len(fp)} FP, {len(fn)} FN at threshold {thr:.4f}")
    if counts:
        pd.DataFrame(counts).to_csv(out / "error_counts_by_condition.csv", index=False)
        print(pd.DataFrame(counts).to_string(index=False))


if __name__ == "__main__":
    main()
