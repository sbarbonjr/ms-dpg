"""Run the extended benchmarks of PROTOCOL.md, one resumable job per dataset, label mode and seed.

Each job writes one JSON file in results/extended_benchmarks/raw/. analyze.py collates them.
"""
from __future__ import annotations

import argparse
import json
import time
from itertools import product
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.multioutput import MultiOutputClassifier

from dpg_mtl.baselines import shap_importances
from dpg_mtl.data import split_60_20_20
from dpg_mtl.models import GRID, macro_f1
from dpg_mtl.msdpg import MSDPG
from dpg_mtl.predicates import quantile_edges
from experiments.extended_benchmarks.datasets import LABEL_MODES, NEW_DATASETS, load_benchmark
from experiments.permutation_controls import (conditionally_permute_columns, jointly_permute_rows,
                                              mean_abs_phi)
from experiments.postreg_explanation_followup import SHAP_ROWS, br_shap_importances
from experiments.postreg_permutation_and_graph import independently_permute_columns

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "results" / "extended_benchmarks" / "raw"
COMPARISONS = [("native", "native_hp"), ("native_hp", "br"), ("native_hp", "native_hp2"),
               ("native", "native2"), ("native", "br")]


def forest(seed, jobs, **hp):
    return RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=jobs, **hp)


def fit_matched(Xtr, Ytr, Xv, Yv, seed, jobs):
    """dpg_mtl.models.fit_matched with bounded n_jobs, as in experiments/sens_yeast14.py."""
    native = forest(seed, jobs).fit(Xtr, Ytr)
    native_f1 = macro_f1(Yv, native.predict(Xv))
    best = None
    for depth, leaf, features in GRID:
        br = MultiOutputClassifier(forest(seed, jobs, max_depth=depth, min_samples_leaf=leaf,
                                          max_features=features)).fit(Xtr, Ytr)
        gap = abs(macro_f1(Yv, br.predict(Xv)) - native_f1)
        if best is None or gap < best[0]:
            best = (gap, br, (depth, leaf, features))
    return native, best[1], best[2]


def spf_matrix(model, edges, binary_relevance=False):
    build = MSDPG.from_binary_relevance if binary_relevance else MSDPG.from_native
    return build(model, mode="q32", edges=edges).spf_matrix()


def off_diagonal(matrix):
    return matrix[~np.eye(len(matrix), dtype=bool)]


def test_auc(model, Xte, Yte):
    proba = model.predict_proba(Xte)
    return float(np.nanmean([roc_auc_score(Yte[:, l], proba[l][:, 1]) if len(np.unique(Yte[:, l])) == 2 else np.nan
                             for l in range(Yte.shape[1])]))


def run_job(name, labels, seed, jobs, with_shap, overwrite):
    path = RAW / f"{name}__{labels}__s{seed}.json"
    if path.exists() and not overwrite:
        return str(path), "skipped"
    timing = {}
    start = time.time()
    data = load_benchmark(name, labels)
    Xtr, Ytr, Xv, Yv, Xte, Yte = split_60_20_20(data.X, data.Y, seed)
    edges = quantile_edges(Xtr, 32)

    # Native versus macro-F1-matched BR.
    native, br, params = fit_matched(Xtr, Ytr, Xv, Yv, seed, jobs)
    timing["match"] = time.time() - start
    depth, leaf, features = params
    hp = dict(max_depth=depth, min_samples_leaf=leaf, max_features=features)

    # Equal-hyperparameter control and seed-only references.
    mark = time.time()
    models = {"native": native, "br": br,
              "native2": forest(seed + 1000, jobs).fit(Xtr, Ytr),
              "native_hp": forest(seed, jobs, **hp).fit(Xtr, Ytr),
              "native_hp2": forest(seed + 1000, jobs, **hp).fit(Xtr, Ytr)}
    spf = {k: spf_matrix(m, edges, k == "br") for k, m in models.items()}
    f1 = {k: float(f1_score(Yte, m.predict(Xte), average="macro", zero_division=0)) for k, m in models.items()}
    timing["control"] = time.time() - mark

    shap_values = {}
    if with_shap:
        mark = time.time()
        rows = np.random.default_rng(seed).choice(len(Xte), min(SHAP_ROWS, len(Xte)), replace=False)
        shap_values = {k: (br_shap_importances(m, Xte[rows]) if k == "br" else shap_importances(m, Xte[rows]))
                       for k, m in models.items()}
        timing["shap"] = time.time() - mark

    comparisons = []
    for left, right in COMPARISONS:
        signed = off_diagonal(spf[left] - spf[right])
        row = {"comparison": f"{left} vs {right}", "spf_excess": float(np.median(signed)),
               "spf_abs_diff": float(np.median(np.abs(signed))),
               "median_spf_left": float(np.median(off_diagonal(spf[left]))),
               "median_spf_right": float(np.median(off_diagonal(spf[right]))),
               "f1_left": f1[left], "f1_right": f1[right]}
        if with_shap:
            row["shap_rho"] = float(np.nanmedian([spearmanr(shap_values[left][l], shap_values[right][l]).statistic
                                                  for l in range(Ytr.shape[1])]))
        comparisons.append(row)

    # Label nulls for the native forest.
    mark = time.time()
    versions = {"observed": Ytr,
                "independent": independently_permute_columns(Ytr, 100_000 + seed),
                "joint": jointly_permute_rows(Ytr, 200_000 + seed),
                "conditional": conditionally_permute_columns(Xtr, Ytr, 300_000 + seed)}
    nulls = []
    for version, y in versions.items():
        model = native if version == "observed" else forest(seed, jobs).fit(Xtr, y)
        matrix = spf[("native")] if version == "observed" else spf_matrix(model, edges)
        nulls.append({"version": version, "spf": float(np.median(off_diagonal(matrix))),
                      "mean_abs_phi": mean_abs_phi(y), "test_auc": test_auc(model, Xte, Yte)})
    timing["nulls"] = time.time() - mark
    timing["total"] = time.time() - start

    pairs = [{"source": int(a), "target": int(b), **{f"spf_{k}": float(v[a, b]) for k, v in spf.items()}}
             for a, b in product(range(Ytr.shape[1]), repeat=2) if a != b]
    record = {"dataset": name, "labels": labels, "seed": seed, "n_train": len(Xtr), "n_features": Xtr.shape[1],
              "n_labels": Ytr.shape[1], "cardinality": float(data.Y.sum(1).mean()), "br_parameters": repr(params),
              "macro_f1": f1, "comparisons": comparisons, "nulls": nulls, "pairs": pairs, "timing_seconds": timing}
    RAW.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record))
    temporary.replace(path)
    return str(path), f"{timing['total']:.0f}s"


def jobs_for(datasets, modes, seeds):
    for name, mode, seed in product(datasets, modes, seeds):
        if mode == "min20" and name == "image":
            continue  # identical to top8 (PROTOCOL.md)
        yield name, mode, seed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=list(NEW_DATASETS))
    parser.add_argument("--labels", nargs="+", default=list(LABEL_MODES), choices=LABEL_MODES)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    parser.add_argument("--outer", type=int, default=10, help="parallel jobs")
    parser.add_argument("--inner", type=int, default=3, help="threads per forest")
    parser.add_argument("--skip-shap", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    jobs = list(jobs_for(args.datasets, args.labels, args.seeds))
    print(f"{len(jobs)} jobs", flush=True)
    done = Parallel(n_jobs=args.outer, verbose=10)(
        delayed(run_job)(*job, args.inner, not args.skip_shap, args.overwrite) for job in jobs)
    for path, status in done:
        print(status, path, flush=True)


if __name__ == "__main__":
    main()
