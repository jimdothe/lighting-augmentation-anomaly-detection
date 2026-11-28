"""Export the small, committable result files into the repository's results/ folder.

results/run_log.csv : one row per model, setting, category and seed, with the
                      checkpoint location, validation-score file and reload command.
results/auroc.csv   : changed-light and regular-light AUROC by category, setting
                      and seed (after test scoring), plus the full metric tables
                      copied from <output_root>/analysis/.

Paths are written relative to project.output_root (the shared Drive folder), so
every teammate can find them from their own mount.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd

from _common import REPO, base_parser, iter_run_dirs, load

from lightad.utils import read_json


def main():
    p = base_parser(__doc__)
    p.add_argument("--out", default=str(REPO / "results"))
    args = p.parse_args()
    cfg = load(args)
    root = Path(cfg["project"]["output_root"])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for rd in iter_run_dirs(cfg):
        info = read_json(rd / "run_info.json") if (rd / "run_info.json").exists() else {}
        rel = rd.relative_to(root).as_posix()
        done = (rd / "model_final.pt").exists()
        rows.append({
            "model": info.get("model", rd.name.split("_")[0]),
            "setting": info.get("setting", rd.name.split("_")[1]),
            "category": rd.parent.name,
            "seed": info.get("seed", rd.name.rsplit("seed", 1)[-1]),
            "status": "done" if done else "in_progress",
            "train_steps": info.get("train_steps"),
            "train_minutes": round(info["train_seconds"] / 60, 1) if "train_seconds" in info else None,
            "gpu": info.get("env", {}).get("gpu"),
            "config_hash": info.get("config_hash"),
            "checkpoint": f"<output_root>/{rel}/model_final.pt" if done else "",
            "val_scores": f"<output_root>/{rel}/scores_val.csv" if (rd / "scores_val.csv").exists() else "",
            "test_scores": f"<output_root>/{rel}/scores_test.csv" if (rd / "scores_test.csv").exists() else "",
            "reload_command": (f"python scripts/evaluate.py --split val --overwrite "
                               f"--run_dir \"$OUTPUT_ROOT/{rel}\"") if done else "",
        })
    if rows:
        pd.DataFrame(rows).to_csv(out / "run_log.csv", index=False)
        print(f"wrote {out / 'run_log.csv'} ({len(rows)} runs); <output_root> = {root}")
    else:
        print("No runs found.")

    analysis = root / "analysis"
    per_run = analysis / "per_run_metrics.csv"
    if per_run.exists():
        pr = pd.read_csv(per_run)
        cols = ["category", "model", "setting", "seed", "auroc_shifted", "auroc_regular"]
        pr[cols].rename(columns={"auroc_shifted": "auroc_changed_light",
                                 "auroc_regular": "auroc_regular_light"}).to_csv(out / "auroc.csv", index=False)
        print(f"wrote {out / 'auroc.csv'}")
        for name in ["summary_by_setting.csv", "primary_metric.csv", "bootstrap_comparisons.csv",
                     "per_run_metrics.csv", "cost.csv", "latency.csv", "results.md"]:
            if (analysis / name).exists():
                shutil.copy2(analysis / name, out / name)
        figs = analysis / "figures"
        if figs.exists():
            (out / "figures").mkdir(exist_ok=True)
            for f in figs.glob("per_condition_auroc_*.png"):
                shutil.copy2(f, out / "figures" / f.name)
        errs = analysis / "errors"
        if errs.exists():
            (out / "figures").mkdir(exist_ok=True)
            for f in errs.glob("*.png"):
                shutil.copy2(f, out / "figures" / f.name)
            if (errs / "error_counts_by_condition.csv").exists():
                shutil.copy2(errs / "error_counts_by_condition.csv", out / "error_counts_by_condition.csv")
    else:
        print("No test metrics yet (run analyze.py after test scoring); auroc.csv not written.")


if __name__ == "__main__":
    main()
