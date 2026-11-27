"""Detection metrics, validation threshold, and the paired scene-cluster bootstrap."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score

RUN_KEYS = ["model", "setting", "seed", "category"]


# ---------------------------------------------------------------- basic metrics
def auroc_columns(labels: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Mann-Whitney AUROC for each column of `scores` (n,k); ties get half credit."""
    labels = np.asarray(labels).astype(bool)
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim == 1:
        scores = scores[:, None]
    n_pos, n_neg = labels.sum(), (~labels).sum()
    if n_pos == 0 or n_neg == 0:
        return np.full(scores.shape[1], np.nan)
    ranks = rankdata(scores, axis=0)
    return (ranks[labels].sum(axis=0) - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def auroc(labels, scores) -> float:
    return float(auroc_columns(labels, scores)[0])


def auprc(labels, scores) -> float:
    labels = np.asarray(labels)
    if labels.min() == labels.max():
        return float("nan")
    return float(average_precision_score(labels, scores))


def val_threshold(val_scores, percentile: float) -> float:
    return float(np.percentile(np.asarray(val_scores, dtype=np.float64), percentile))


def rates_at(labels, scores, thr: float) -> tuple[float, float]:
    labels = np.asarray(labels).astype(bool)
    pred = np.asarray(scores) > thr
    recall = pred[labels].mean() if labels.any() else np.nan
    fpr = pred[~labels].mean() if (~labels).any() else np.nan
    return float(recall), float(fpr)


# ---------------------------------------------------------------- per-run table
def run_metrics(test: pd.DataFrame, val: pd.DataFrame, cfg: dict) -> dict:
    """Metrics for one run (one model/setting/seed/category)."""
    shifted = cfg["data"]["shifted_conditions"]
    thr = val_threshold(val["score"], cfg["evaluation"]["threshold_percentile"])
    out = {"threshold": thr, "val_score_mean": float(val["score"].mean()),
           "val_score_std": float(val["score"].std()), "n_test": len(test)}
    groups = {"shifted": test[test["condition"].isin(shifted)],
              "regular": test[test["condition"] == "regular"],
              "all": test}
    for cond in cfg["data"]["conditions"]:
        if cond != "regular":
            groups[cond] = test[test["condition"] == cond]
    for name, g in groups.items():
        if g.empty:
            continue
        out[f"auroc_{name}"] = auroc(g["label"], g["score"])
        out[f"auprc_{name}"] = auprc(g["label"], g["score"])
        r, f = rates_at(g["label"], g["score"], thr)
        out[f"recall_{name}"] = r
        out[f"fpr_{name}"] = f
    return out


# ---------------------------------------------------------------- bootstrap
def _category_arrays(test: pd.DataFrame, model: str, setting: str, seeds, conditions):
    sub = test[(test["model"] == model) & (test["setting"] == setting)
               & (test["seed"].isin(seeds)) & (test["condition"].isin(conditions))]
    piv = sub.pivot_table(index="image", columns="seed", values="score")
    meta = sub.drop_duplicates("image").set_index("image").loc[piv.index]
    return piv[sorted(seeds)].to_numpy(), meta["label"].to_numpy(), meta["scene_id"].to_numpy(), piv.index


def paired_scene_bootstrap(test: pd.DataFrame, a: tuple[str, str], b: tuple[str, str],
                           categories, conditions, n_iter: int, seed: int, ci: float = 0.95) -> dict:
    """Bootstrap of mean-over-seeds AUROC(a) - AUROC(b), resampling physical scenes.

    Scenes are resampled with replacement separately among normal and anomalous
    scenes (stratified), and every lighting view of a sampled scene is kept, so
    correlated views of one object never count as independent evidence.
    Results are averaged equally across categories (the primary-metric rule).
    """
    rng = np.random.default_rng(seed)
    per_cat = []
    for cat in categories:
        tc = test[test["category"] == cat]
        seeds_a = set(tc[(tc["model"] == a[0]) & (tc["setting"] == a[1])]["seed"])
        seeds_b = set(tc[(tc["model"] == b[0]) & (tc["setting"] == b[1])]["seed"])
        if not seeds_a or not seeds_b:
            continue
        sa, la, sc, ia = _category_arrays(tc, a[0], a[1], seeds_a, conditions)
        sb, lb, _, ib = _category_arrays(tc, b[0], b[1], seeds_b, conditions)
        if not ia.equals(ib):
            sb = pd.DataFrame(sb, index=ib).loc[ia].to_numpy()
        scenes = pd.Series(np.arange(len(sc))).groupby(sc).apply(list)
        lab_by_scene = pd.Series(la).groupby(sc).first()
        good = [scenes[s] for s in scenes.index if lab_by_scene[s] == 0]
        bad = [scenes[s] for s in scenes.index if lab_by_scene[s] == 1]
        per_cat.append(dict(cat=cat, sa=sa, sb=sb, labels=la, good=good, bad=bad,
                            n_seeds_a=len(seeds_a), n_seeds_b=len(seeds_b)))
    if not per_cat:
        return {}

    def stat(rows_by_cat):
        da, db = [], []
        for pc, rows in zip(per_cat, rows_by_cat):
            l = pc["labels"][rows]
            da.append(np.nanmean(auroc_columns(l, pc["sa"][rows])))
            db.append(np.nanmean(auroc_columns(l, pc["sb"][rows])))
        return np.mean(da), np.mean(db)

    full = [np.arange(len(pc["labels"])) for pc in per_cat]
    est_a, est_b = stat(full)
    diffs, va, vb = np.empty(n_iter), np.empty(n_iter), np.empty(n_iter)
    for i in range(n_iter):
        rows = []
        for pc in per_cat:
            g = rng.integers(0, len(pc["good"]), len(pc["good"]))
            k = rng.integers(0, len(pc["bad"]), len(pc["bad"]))
            rows.append(np.concatenate([np.concatenate([pc["good"][j] for j in g]),
                                        np.concatenate([pc["bad"][j] for j in k])]))
        va[i], vb[i] = stat(rows)
        diffs[i] = va[i] - vb[i]
    lo, hi = (1 - ci) / 2 * 100, (1 + ci) / 2 * 100
    return {
        "a": f"{a[0]}:{a[1]}", "b": f"{b[0]}:{b[1]}", "categories": ",".join(p["cat"] for p in per_cat),
        "n_scenes": sum(len(p["good"]) + len(p["bad"]) for p in per_cat),
        "n_seeds_a": per_cat[0]["n_seeds_a"], "n_seeds_b": per_cat[0]["n_seeds_b"],
        "auroc_a": est_a, "auroc_a_ci_low": np.percentile(va, lo), "auroc_a_ci_high": np.percentile(va, hi),
        "auroc_b": est_b, "auroc_b_ci_low": np.percentile(vb, lo), "auroc_b_ci_high": np.percentile(vb, hi),
        "diff": est_a - est_b, "diff_ci_low": np.percentile(diffs, lo), "diff_ci_high": np.percentile(diffs, hi),
        "p_diff_le_0": float((diffs <= 0).mean()),
    }
