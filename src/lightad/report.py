"""Loading scores, building tables, hypothesis verdicts, and figures."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .metrics import RUN_KEYS, paired_scene_bootstrap, run_metrics  # noqa: E402
from .utils import read_json  # noqa: E402

SETTING_ORDER = ["REF", "S00", "S10", "S01", "S11"]
COMPARISONS = [  # (name, A, B) -> reports AUROC(A) - AUROC(B)
    ("Main: S11 vs S00", ("efficientad", "S11"), ("efficientad", "S00")),
    ("Ablation 1 (brightness removed): S11 vs S01", ("efficientad", "S11"), ("efficientad", "S01")),
    ("Ablation 2 (contrast removed): S11 vs S10", ("efficientad", "S11"), ("efficientad", "S10")),
    ("Brightness alone: S10 vs S00", ("efficientad", "S10"), ("efficientad", "S00")),
    ("Contrast alone: S01 vs S00", ("efficientad", "S01"), ("efficientad", "S00")),
    ("EfficientAD S00 vs reference AE", ("efficientad", "S00"), ("refae", "REF")),
]


# ---------------------------------------------------------------- loading
def load_scores(run_dirs, split: str) -> pd.DataFrame:
    frames = [pd.read_csv(rd / f"scores_{split}.csv", keep_default_na=False)
              for rd in run_dirs if (rd / f"scores_{split}.csv").exists()]
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df["seed"] = df["seed"].astype(int)
    return df


def load_run_info(run_dirs) -> pd.DataFrame:
    rows = []
    for rd in run_dirs:
        f = rd / "run_info.json"
        if f.exists():
            info = read_json(f)
            env = info.pop("env", {})
            rows.append({**{k: v for k, v in info.items() if not isinstance(v, dict)},
                         "gpu": env.get("gpu"), "torch": env.get("torch")})
    return pd.DataFrame(rows)


def setting_sort(df: pd.DataFrame) -> pd.DataFrame:
    key = df["setting"].map({s: i for i, s in enumerate(SETTING_ORDER)})
    return df.assign(_k=key).sort_values(["category", "_k", "seed"] if "seed" in df else ["category", "_k"]).drop(columns="_k")


# ---------------------------------------------------------------- tables
def per_run_table(test: pd.DataFrame, val: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    rows = []
    for key, t in test.groupby(RUN_KEYS):
        v = val
        for k, value in zip(RUN_KEYS, key):
            v = v[v[k] == value]
        if v.empty:
            continue
        rows.append({**dict(zip(RUN_KEYS, key)), **run_metrics(t, v, cfg)})
    return setting_sort(pd.DataFrame(rows))


def summary_table(per_run: pd.DataFrame) -> pd.DataFrame:
    metric_cols = [c for c in per_run.columns if c.startswith(("auroc_", "auprc_", "recall_", "fpr_"))]
    g = per_run.groupby(["model", "setting", "category"])[metric_cols]
    out = g.mean().add_suffix("_mean").join(g.std(ddof=1).add_suffix("_std"))
    out["n_seeds"] = per_run.groupby(["model", "setting", "category"]).size()
    return setting_sort(out.reset_index())


def primary_table(per_run: pd.DataFrame) -> pd.DataFrame:
    """Primary metric: shifted-light AUROC, averaged equally across categories (per seed)."""
    piv = per_run.groupby(["model", "setting", "seed"])["auroc_shifted"].mean().reset_index()
    ncat = per_run.groupby(["model", "setting", "seed"])["category"].nunique().values
    piv["n_categories"] = ncat
    s = piv.groupby(["model", "setting"]).agg(
        primary_mean=("auroc_shifted", "mean"), primary_std=("auroc_shifted", "std"),
        n_seeds=("seed", "nunique"), n_categories=("n_categories", "max")).reset_index()
    return setting_sort(s.assign(category="all"))


def bootstrap_table(test: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    ev = cfg["evaluation"]
    cats = sorted(test["category"].unique())
    groups = {"shifted": cfg["data"]["shifted_conditions"], "regular": ["regular"]}
    rows = []
    for name, a, b in COMPARISONS:
        for scope in cats + (["all"] if len(cats) > 1 else []):
            use = cats if scope == "all" else [scope]
            for gname, conds in groups.items():
                r = paired_scene_bootstrap(test, a, b, use, conds, ev["bootstrap_iters"],
                                           ev["bootstrap_seed"], ev["ci"])
                if r:
                    rows.append({"comparison": name, "scope": scope, "lighting": gname, **r})
    return pd.DataFrame(rows)


def hypothesis_verdicts(boot: pd.DataFrame, cfg: dict) -> list[str]:
    tol = cfg["evaluation"]["h2_tolerance"]
    main = boot[boot["comparison"].str.startswith("Main")]
    if main.empty:
        return ["Main comparison (S11 vs S00) not available yet."]
    lines = []
    h1 = main[(main["lighting"] == "shifted") & (main["scope"] != "all")]
    supported = h1[h1["diff_ci_low"] > 0]
    lines.append("**H1** (S11 improves shifted-light AUROC over S00 for at least one category): "
                 + ("SUPPORTED for " + ", ".join(supported["scope"]) if len(supported)
                    else "NOT SUPPORTED (no category has a 95% CI above 0)"))
    for r in h1.itertuples():
        lines.append(f"  - {r.scope}: diff {r.diff:+.4f} [{r.diff_ci_low:+.4f}, {r.diff_ci_high:+.4f}]")
    h2 = main[main["lighting"] == "regular"]
    lines.append(f"**H2** (regular-light AUROC under S11 drops by at most {tol*100:.0f} points vs S00):")
    for r in h2.itertuples():
        if r.diff_ci_low >= -tol:
            v = "SUPPORTED (whole CI within tolerance)"
        elif r.diff >= -tol:
            v = "INCONCLUSIVE (point estimate within tolerance, CI extends beyond)"
        else:
            v = "NOT SUPPORTED (point estimate exceeds tolerance)"
        lines.append(f"  - {r.scope}: diff {r.diff:+.4f} [{r.diff_ci_low:+.4f}, {r.diff_ci_high:+.4f}] -> {v}")
    return lines


def to_markdown(df: pd.DataFrame, floatfmt: str = "{:.4f}") -> str:
    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return "" if np.isnan(v) else floatfmt.format(v)
        return str(v)
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(fmt(v) for v in row) + " |")
    return "\n".join(lines)


# ---------------------------------------------------------------- figures
def fig_per_condition(per_run: pd.DataFrame, cfg: dict, out: Path) -> None:
    conds = ["regular"] + list(cfg["data"]["shifted_conditions"])
    cols = ["auroc_regular"] + [f"auroc_{c}" for c in cfg["data"]["shifted_conditions"]]
    for cat, d in per_run.groupby("category"):
        settings = [s for s in SETTING_ORDER if s in set(d["setting"])]
        fig, ax = plt.subplots(figsize=(10, 4.5))
        w = 0.8 / max(len(settings), 1)
        x = np.arange(len(conds))
        for i, s in enumerate(settings):
            ds = d[d["setting"] == s][cols]
            ax.bar(x + i * w - 0.4 + w / 2, ds.mean().values, w, yerr=ds.std(ddof=1).fillna(0).values,
                   capsize=2, label=f"{s} (n={len(ds)})")
        ax.set_xticks(x, conds)
        ax.set_ylabel("Image AUROC (mean ± sd over seeds)")
        ax.set_ylim(0.4, 1.0)
        ax.axhline(0.5, color="grey", lw=0.8, ls=":")
        ax.set_title(f"{cat}: AUROC per lighting condition")
        ax.legend(ncol=len(settings), fontsize=8, loc="lower left")
        fig.tight_layout()
        fig.savefig(out / f"per_condition_auroc_{cat}.png", dpi=150)
        plt.close(fig)


def fig_score_distributions(test: pd.DataFrame, val: pd.DataFrame, per_run: pd.DataFrame,
                            cfg: dict, out: Path, seed: int) -> None:
    conds = cfg["data"]["conditions"]
    for (cat, model, setting), t in test[test["seed"] == seed].groupby(["category", "model", "setting"]):
        v = val[(val["category"] == cat) & (val["model"] == model) & (val["setting"] == setting) & (val["seed"] == seed)]
        thr = per_run[(per_run["category"] == cat) & (per_run["setting"] == setting)
                      & (per_run["model"] == model) & (per_run["seed"] == seed)]["threshold"]
        fig, ax = plt.subplots(figsize=(10, 4))
        data, labels = [v["score"].values], ["val\n(normal)"]
        for c in conds:
            for lab, name in ((0, "good"), (1, "bad")):
                data.append(t[(t["condition"] == c) & (t["label"] == lab)]["score"].values)
                labels.append(f"{c}\n{name}")
        ax.boxplot(data, showfliers=True)
        ax.set_xticks(range(1, len(labels) + 1), labels)
        if len(thr):
            ax.axhline(float(thr.iloc[0]), color="red", ls="--", lw=1, label="val 95th pct threshold")
            ax.legend(fontsize=8)
        ax.tick_params(axis="x", labelsize=7)
        ax.set_ylabel("image score")
        ax.set_title(f"{cat} | {model} {setting} seed {seed}: score distributions")
        fig.tight_layout()
        fig.savefig(out / f"scores_{cat}_{model}_{setting}_seed{seed}.png", dpi=150)
        plt.close(fig)


def fig_training_curves(run_dirs, out: Path) -> None:
    logs = [(rd, rd / "train_log.csv") for rd in run_dirs if (rd / "train_log.csv").exists()]
    if not logs:
        return
    by_cat: dict[str, list] = {}
    for rd, f in logs:
        by_cat.setdefault(rd.parent.name, []).append((rd.name, pd.read_csv(f)))
    for cat, items in by_cat.items():
        fig, ax = plt.subplots(figsize=(9, 4))
        for name, d in items:
            if "loss" in d:
                ax.plot(d["step"], d["loss"], lw=0.8, label=name)
        ax.set_yscale("log")
        ax.set_xlabel("step")
        ax.set_ylabel("training loss")
        ax.set_title(f"{cat}: training curves")
        ax.legend(fontsize=6, ncol=2)
        fig.tight_layout()
        fig.savefig(out / f"training_curves_{cat}.png", dpi=150)
        plt.close(fig)
