"""Aggregate all runs into metric tables, bootstrap comparisons, verdicts and figures.

Before the test set is scored this produces validation diagnostics only
(threshold, validation score spread, training curves, cost). After
`evaluate.py --split test` it produces the full results.

Outputs go to <output_root>/analysis/:
  per_run_metrics.csv        one row per model/setting/seed/category
  summary_by_setting.csv     mean and sd over seeds
  primary_metric.csv         shifted-light AUROC averaged across categories
  bootstrap_comparisons.csv  paired scene-cluster bootstrap differences
  cost.csv                   training time / memory (+ latency if benchmarked)
  results.md                 all of the above as markdown + H1/H2 verdicts
  figures/*.png
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from _common import base_parser, iter_run_dirs, load

from lightad import report


def main():
    p = base_parser(__doc__)
    p.add_argument("--tag", default=None)
    p.add_argument("--no_bootstrap", action="store_true")
    p.add_argument("--figure_seed", type=int, default=None, help="seed used for score-distribution plots")
    args = p.parse_args()
    cfg = load(args)
    out = Path(cfg["project"]["output_root"]) / ("analysis" if not args.tag else f"analysis_{args.tag}")
    figs = out / "figures"
    figs.mkdir(parents=True, exist_ok=True)

    run_dirs = iter_run_dirs(cfg, args.tag)
    val = report.load_scores(run_dirs, "val")
    test = report.load_scores(run_dirs, "test")
    info = report.load_run_info(run_dirs)
    md = ["# Results\n", f"Runs found: {len(run_dirs)}  |  with val scores: "
          f"{val['run'].nunique() if len(val) else 0}  |  with test scores: {test['run'].nunique() if len(test) else 0}\n"]

    # ---- cost
    bench_dir = Path(cfg["project"]["output_root"]) / "benchmarks"
    bench = pd.concat([pd.read_json(f, typ="series").to_frame().T for f in sorted(bench_dir.glob("*.json"))],
                      ignore_index=True) if bench_dir.exists() and any(bench_dir.glob("*.json")) else pd.DataFrame()
    if len(info):
        cost_cols = [c for c in ["category", "model", "setting", "seed", "train_steps", "train_seconds",
                                 "sec_per_step", "peak_train_memory_gb (last session)", "n_trainable_params",
                                 "gpu", "torch"] if c in info]
        cost = report.setting_sort(info[cost_cols])
        cost.to_csv(out / "cost.csv", index=False)
        md += ["## Training cost\n", report.to_markdown(cost, "{:.4g}"), ""]
    if len(bench):
        bench.to_csv(out / "latency.csv", index=False)
        md += ["## Inference latency\n", report.to_markdown(bench, "{:.4g}"), ""]
    report.fig_training_curves(run_dirs, figs)

    # ---- validation diagnostics
    if len(val):
        vd = (val.groupby(["category", "model", "setting", "seed"])["score"]
                 .describe(percentiles=[0.5, 0.95])[["count", "mean", "std", "50%", "95%", "max"]]
                 .reset_index())
        vd = report.setting_sort(vd)
        vd.to_csv(out / "val_diagnostics.csv", index=False)
        md += ["## Validation (normal, regular light) score diagnostics\n",
               "The 95% column is the decision threshold used for recall/FPR.\n",
               report.to_markdown(vd), ""]

    if test.empty:
        md.append("_No test scores yet: freeze the protocol, then run evaluate.py --split test._")
        (out / "results.md").write_text("\n".join(md))
        print(f"Validation-only analysis written to {out}")
        return

    # ---- test metrics
    per_run = report.per_run_table(test, val, cfg)
    per_run.to_csv(out / "per_run_metrics.csv", index=False)
    summ = report.summary_table(per_run)
    summ.to_csv(out / "summary_by_setting.csv", index=False)
    prim = report.primary_table(per_run)
    prim.to_csv(out / "primary_metric.csv", index=False)

    main_cols = ["model", "setting", "seed", "category", "auroc_shifted", "auroc_regular", "auprc_shifted",
                 "recall_shifted", "fpr_shifted", "recall_regular", "fpr_regular", "threshold"]
    cond_cols = ["model", "setting", "seed", "category", "auroc_regular"] + \
        [f"auroc_{c}" for c in cfg["data"]["shifted_conditions"]]
    md += ["## Primary metric (shifted-light AUROC, equal weight per category)\n", report.to_markdown(prim), "",
           "## Per-run metrics\n", report.to_markdown(per_run[[c for c in main_cols if c in per_run]]), "",
           "## Per-condition AUROC\n", report.to_markdown(per_run[[c for c in cond_cols if c in per_run]]), ""]

    if not args.no_bootstrap:
        boot = report.bootstrap_table(test, cfg)
        boot.to_csv(out / "bootstrap_comparisons.csv", index=False)
        if len(boot):
            show = boot[["comparison", "scope", "lighting", "n_scenes", "n_seeds_a", "n_seeds_b",
                         "auroc_a", "auroc_b", "diff", "diff_ci_low", "diff_ci_high"]]
            md += ["## Paired scene-cluster bootstrap (AUROC A - B, mean over seeds)\n",
                   report.to_markdown(show), "", "## Hypotheses\n", *report.hypothesis_verdicts(boot, cfg), ""]

    report.fig_per_condition(per_run, cfg, figs)
    seed = args.figure_seed if args.figure_seed is not None else int(sorted(test["seed"].unique())[0])
    report.fig_score_distributions(test, val, per_run, cfg, figs, seed)
    (out / "results.md").write_text("\n".join(md))
    print(f"Analysis written to {out}")
    print("\n".join(md[-12:]))


if __name__ == "__main__":
    main()
