"""Sensitivity analysis: yeast with all 14 labels (not registered).

The registered protocol keeps the 8 most frequent yeast labels.  This script
repeats the T4 comparison (native vs macro-F1-matched BR, q32 SPF) and the
equal-hyperparameter control on all 14 labels, parallelised over seeds.
Outputs: results/sens_yeast14/.
"""
from __future__ import annotations

from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import wilcoxon
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.multioutput import MultiOutputClassifier

from dpg_mtl.data import load_openml, split_60_20_20
from dpg_mtl.metrics import tc
from dpg_mtl.models import GRID, macro_f1
from dpg_mtl.predicates import quantile_edges
from dpg_mtl.sinks import extract_br_fractional_sinks, extract_native_fractional_sinks

OUT = Path(__file__).resolve().parents[1] / "results" / "sens_yeast14"
JOBS_PER_SEED = 3


def fit_matched(X_train, Y_train, X_val, Y_val, seed):
    """Same protocol as dpg_mtl.models.fit_matched, with bounded n_jobs."""
    native = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=JOBS_PER_SEED).fit(X_train, Y_train)
    native_f1 = macro_f1(Y_val, native.predict(X_val))
    best = None
    for depth, leaf, features in GRID:
        base = RandomForestClassifier(n_estimators=200, random_state=seed, max_depth=depth,
                                      min_samples_leaf=leaf, max_features=features, n_jobs=JOBS_PER_SEED)
        br = MultiOutputClassifier(base).fit(X_train, Y_train)
        gap = abs(macro_f1(Y_val, br.predict(X_val)) - native_f1)
        if best is None or gap < best[0]:
            best = (gap, br, (depth, leaf, features))
    return native, best[1], best[2]


def run_seed(seed):
    ds = load_openml("yeast", all_labels=True)
    Xtr, Ytr, Xv, Yv, Xte, Yte = split_60_20_20(ds.X, ds.Y, seed)
    native, br, params = fit_matched(Xtr, Ytr, Xv, Yv, seed)
    depth, leaf, features = params
    native_hp = RandomForestClassifier(n_estimators=200, random_state=seed, max_depth=depth, min_samples_leaf=leaf,
                                       max_features=features, n_jobs=JOBS_PER_SEED).fit(Xtr, Ytr)
    edges = quantile_edges(Xtr, 32)
    res = {"native": extract_native_fractional_sinks(native, "q32", edges),
           "native_hp": extract_native_fractional_sinks(native_hp, "q32", edges),
           "br": extract_br_fractional_sinks(br, "q32", edges)}
    f1 = {k: f1_score(Yte, m.predict(Xte), average="macro", zero_division=0)
          for k, m in (("native", native), ("native_hp", native_hp), ("br", br))}
    rows = []
    for a, b in permutations(range(Ytr.shape[1]), 2):
        v = {k: tc(r.path_records, r.gains, a, b) for k, r in res.items()}
        rows.append({"seed": seed, "source": a, "target": b, "tc_native": v["native"], "tc_native_hp": v["native_hp"],
                     "tc_br": v["br"], "excess": v["native"] - v["br"], "excess_equal_hp": v["native_hp"] - v["br"],
                     "native_macro_f1": f1["native"], "native_hp_macro_f1": f1["native_hp"],
                     "br_macro_f1": f1["br"], "br_parameters": repr(params)})
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    results = Parallel(n_jobs=10, verbose=5)(delayed(run_seed)(seed) for seed in range(10))
    frame = pd.DataFrame([r for rows in results for r in rows])
    frame.to_csv(OUT / "pairs.csv", index=False)
    seed_level = frame.groupby("seed").agg(excess=("excess", "median"), excess_equal_hp=("excess_equal_hp", "median"),
                                           native_f1=("native_macro_f1", "first"), br_f1=("br_macro_f1", "first"),
                                           native_hp_f1=("native_hp_macro_f1", "first"))
    seed_level["f1_gap"] = (seed_level.native_f1 - seed_level.br_f1).abs()
    seed_level.to_csv(OUT / "seeds.csv")
    summary = {"median_excess": seed_level.excess.median(), "q25": seed_level.excess.quantile(.25),
               "q75": seed_level.excess.quantile(.75), "wilcoxon_p": wilcoxon(seed_level.excess, alternative="greater").pvalue,
               "positive_seeds": (seed_level.excess > 0).mean(), "median_excess_equal_hp": seed_level.excess_equal_hp.median(),
               "median_abs_f1_gap": seed_level.f1_gap.median()}
    pd.Series(summary).to_csv(OUT / "summary.csv")
    print(pd.Series(summary).round(4))


if __name__ == "__main__":
    main()
