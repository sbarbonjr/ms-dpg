"""Separate the two effects of the independent label-permutation null.

Independent column permutation removes both the feature-label signal and the label-label
dependence.  Two further training-label transformations isolate each effect:

    joint        permute the rows of Y as a block: label dependence kept, signal removed
    conditional  permute each y_l within deciles of its out-of-fold score p_l(x) from a
                 single-label forest: signal through p_l kept, dependence beyond what the
                 features explain removed

For each version the native forest is refitted and we report median SPF, the mean
absolute phi between label columns, and the mean test ROC AUC against the original test
labels (signal check).  Outputs go to results/permutation_controls_*.csv.
"""
from __future__ import annotations

from itertools import combinations, permutations
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict

from dpg_mtl.data import load_openml, split_60_20_20
from dpg_mtl.metrics import tc
from dpg_mtl.predicates import quantile_edges
from dpg_mtl.sinks import extract_native_fractional_sinks
from experiments.postreg_permutation_and_graph import independently_permute_columns

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("emotions", "scene", "yeast")


def jointly_permute_rows(y, seed):
    return y[np.random.default_rng(seed).permutation(len(y))]


def conditionally_permute_columns(x, y, seed, n_bins=10):
    rng = np.random.default_rng(seed)
    out = y.copy()
    for j in range(y.shape[1]):
        score = cross_val_predict(RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=1),
                                  x, y[:, j], cv=5, method="predict_proba")[:, 1]
        bins = np.unique(np.quantile(score, np.linspace(0, 1, n_bins + 1)[1:-1]))
        strata = np.searchsorted(bins, score, side="right")
        for s in np.unique(strata):
            idx = np.flatnonzero(strata == s)
            out[idx, j] = y[rng.permutation(idx), j]
    return out


def mean_abs_phi(y):
    return float(np.nanmean([abs(np.corrcoef(y[:, a], y[:, b])[0, 1]) for a, b in combinations(range(y.shape[1]), 2)]))


def one_run(name, seed):
    ds = load_openml(name)
    xtr, ytr, _, _, xte, yte = split_60_20_20(ds.X, ds.Y, seed)
    edges = quantile_edges(xtr, 32)
    versions = {
        "observed": ytr,
        "independent": independently_permute_columns(ytr, 100_000 + seed),
        "joint": jointly_permute_rows(ytr, 200_000 + seed),
        "conditional": conditionally_permute_columns(xtr, ytr, 300_000 + seed),
    }
    rows = []
    for version, y in versions.items():
        model = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=1).fit(xtr, y)
        proba = model.predict_proba(xte)
        auc = np.nanmean([roc_auc_score(yte[:, l], proba[l][:, 1]) if len(np.unique(yte[:, l])) == 2 else np.nan
                          for l in range(y.shape[1])])
        r = extract_native_fractional_sinks(model, "q32", edges)
        spf = np.median([tc(r.path_records, r.gains, a, b) for a, b in permutations(range(y.shape[1]), 2)])
        rows.append(dict(dataset=name, seed=seed, version=version, spf=float(spf),
                         mean_abs_phi=mean_abs_phi(y), test_auc=float(auc)))
    return rows


def main():
    rows = Parallel(n_jobs=30)(delayed(one_run)(n, s) for n in DATASETS for s in range(10))
    df = pd.DataFrame([r for rs in rows for r in rs])
    df.to_csv(ROOT / "results" / "permutation_controls_seeds.csv", index=False)
    summary = df.groupby(["dataset", "version"])[["spf", "mean_abs_phi", "test_auc"]].median()
    summary.to_csv(ROOT / "results" / "permutation_controls_summary.csv")
    with pd.option_context("display.width", 200):
        print(summary.round(3))


if __name__ == "__main__":
    main()
