"""Show which planned runs are done, in progress, or not started (plus a pilot time forecast)."""
from __future__ import annotations

import pandas as pd

from _common import base_parser, load

from lightad.utils import read_json, run_dir_for, runs_root


def last_logged_step(rd):
    f = rd / "train_log.csv"
    if not f.exists():
        return None
    try:
        return int(pd.read_csv(f)["step"].iloc[-1])
    except Exception:
        return None


def main():
    p = base_parser(__doc__)
    p.add_argument("--tag", default=None)
    args = p.parse_args()
    cfg = load(args)
    rows = []
    for cat in cfg["categories"]:
        planned = [("refae", "REF", s) for s in cfg["seeds"]] + \
                  [("efficientad", st, s) for st in cfg["settings"] for s in cfg["seeds"]]
        for model, setting, seed in planned:
            rd = run_dir_for(cfg, cat, model, setting, seed, args.tag)
            total = cfg["ref_autoencoder" if model == "refae" else "efficientad"]["train_steps"]
            if (rd / "model_final.pt").exists():
                status = "done"
                info = read_json(rd / "run_info.json") if (rd / "run_info.json").exists() else {}
                mins = round(info.get("train_seconds", 0) / 60, 1)
            elif rd.exists():
                step = last_logged_step(rd)
                status = f"in progress ({step or 0}/{total})"
                mins = None
            else:
                status, mins = "not started", None
            rows.append({"category": cat, "model": model, "setting": setting, "seed": seed, "status": status,
                         "train_min": mins, "val_scores": (rd / "scores_val.csv").exists(),
                         "test_scores": (rd / "scores_test.csv").exists()})
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    print(f"\nDone: {(df.status == 'done').sum()}/{len(df)}")

    # Forecast from the pilot runs, if any
    pilot = runs_root(cfg, "pilot")
    infos = [read_json(f) for f in pilot.glob("*/*/run_info.json")] if pilot.exists() else []
    if infos:
        print("\nForecast from pilot runs (full step counts, this GPU):")
        for i in infos:
            full = cfg["ref_autoencoder" if i["model"] == "refae" else "efficientad"]["train_steps"]
            n_fits = len(cfg["seeds"]) * len(cfg["categories"]) * (1 if i["model"] == "refae" else len(cfg["settings"]))
            per_fit = i["sec_per_step"] * full / 3600
            print(f"  {i['model']} {i['setting']} ({i['env'].get('gpu')}): {i['sec_per_step']*1000:.1f} ms/step "
                  f"-> {per_fit:.2f} h per fit, {per_fit * n_fits:.1f} h for {n_fits} fits")


if __name__ == "__main__":
    main()
