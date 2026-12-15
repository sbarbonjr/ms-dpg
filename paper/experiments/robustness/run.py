"""E3-E5 of PROTOCOL.md: one resumable job per dataset and seed.

Refits the native forest and the BR forests with the stored hyperparameters, checks that
both reproduce the stored test macro-F1, and computes, for four matching rules and nine
activity settings, the SPF matrices and the Jaccard overlap of the active predicate sets,
together with the size of both models.
"""
from __future__ import annotations

import argparse
import json
import time
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import f1_score
from sklearn.multioutput import MultiOutputClassifier

from dpg_mtl.data import load_openml, split_60_20_20
from dpg_mtl.metrics import active_predicates
from dpg_mtl.msdpg import MSDPG
from experiments.extended_benchmarks.datasets import NEW_DATASETS, load_benchmark
from experiments.extended_benchmarks.run import forest

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "robustness" / "raw"
EXISTING = ("emotions", "scene", "yeast")
DATASETS = EXISTING + NEW_DATASETS
MATCHING = ("round6", "q16", "q32", "q64")
TOP = (10, 25, 50)
MINIMUM = (.01, .05, .10)
REFERENCE = ("q32", 25, .05)


def edges_for(X, matching):
    """Training quantile edges; q64 uses the existing predicate_key, which only needs the edges."""
    if matching == "round6":
        return None
    bins = int(matching[1:])
    quantiles = np.linspace(0.0, 1.0, bins + 1)
    return [np.quantile(X[:, j], quantiles) for j in range(X.shape[1])]


def stored(name, seed):
    """Stored BR hyperparameters and test macro-F1 of the reference runs."""
    if name in EXISTING:
        rows = pd.read_csv(ROOT / "results/t4_real.csv")
        row = rows[(rows.dataset == name) & (rows.seed == seed)].iloc[0]
        excess = rows[(rows.dataset == name) & (rows.seed == seed)].excess.median()
        return eval(row.br_parameters), row.native_macro_f1, row.br_macro_f1, float(excess)
    job = json.loads((ROOT / f"results/extended_benchmarks/raw/{name}__top8__s{seed}.json").read_text())
    excess = next(c["spf_excess"] for c in job["comparisons"] if c["comparison"] == "native vs br")
    return eval(job["br_parameters"]), job["macro_f1"]["native"], job["macro_f1"]["br"], excess


def load(name):
    if name in EXISTING:
        data = load_openml(name)
        return data.X, data.Y
    data = load_benchmark(name, "top8")
    return data.X, data.Y


def size(model):
    trees = [t for f in (model.estimators_ if isinstance(model, MultiOutputClassifier) else [model])
             for t in f.estimators_]
    depth = [t.tree_.max_depth for t in trees]
    return {"trees": len(trees), "nodes": int(sum(t.tree_.node_count for t in trees)),
            "leaves": int(sum(t.tree_.n_leaves for t in trees)), "mean_depth": float(np.mean(depth)),
            "max_depth": int(max(depth))}


def jaccard(active):
    n = len(active)
    out = np.full((n, n), np.nan)
    for a, b in product(range(n), repeat=2):
        if a != b:
            union = active[a] | active[b]
            out[a, b] = len(active[a] & active[b]) / len(union) if union else 0.0
    return out


def run_job(name, seed, jobs, overwrite):
    path = OUT / f"{name}__s{seed}.json"
    if path.exists() and not overwrite:
        return str(path), "skipped"
    start = time.time()
    X, Y = load(name)
    Xtr, Ytr, _, _, Xte, Yte = split_60_20_20(X, Y, seed)
    (depth, leaf, features), f1_native, f1_br, reference_excess = stored(name, seed)
    models = {"native": forest(seed, jobs).fit(Xtr, Ytr),
              "br": MultiOutputClassifier(forest(seed, jobs, max_depth=depth, min_samples_leaf=leaf,
                                                 max_features=features)).fit(Xtr, Ytr)}
    f1 = {k: float(f1_score(Yte, m.predict(Xte), average="macro", zero_division=0)) for k, m in models.items()}
    record = {"dataset": name, "seed": seed, "n_labels": int(Ytr.shape[1]),
              "f1_difference": {"native": abs(f1["native"] - f1_native), "br": abs(f1["br"] - f1_br)},
              "reference_excess_stored": reference_excess, "size": {k: size(m) for k, m in models.items()},
              "settings": []}
    for matching in MATCHING:
        edges = edges_for(Xtr, matching)
        mode = "round6" if matching == "round6" else "q32"  # mode only selects binning; edges set the bins
        graphs = {"native": MSDPG.from_native(models["native"], mode=mode, edges=edges),
                  "br": MSDPG.from_binary_relevance(models["br"], mode=mode, edges=edges)}
        for top, minimum in product(TOP, MINIMUM):
            entry = {"matching": matching, "top": top, "minimum": minimum}
            for key, graph in graphs.items():
                active = [active_predicates(g, top, minimum) for g in graph.gains]
                entry[key] = {"spf": graph.spf_matrix(top, minimum).tolist(), "jaccard": jaccard(active).tolist(),
                              "active_size": [len(a) for a in active],
                              "empty_pairs": float(np.mean([not (active[a] & active[b])
                                                            for a, b in product(range(len(active)), repeat=2) if a != b]))}
            record["settings"].append(entry)
    record["seconds"] = time.time() - start
    OUT.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record))
    temporary.replace(path)
    return str(path), f"{record['seconds']:.0f}s"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    parser.add_argument("--outer", type=int, default=12)
    parser.add_argument("--inner", type=int, default=3)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    # Heaviest first, so that the long slashdot jobs do not start last.
    order = sorted(product(args.datasets, args.seeds), key=lambda j: j[0] != "slashdot")
    print(f"{len(order)} jobs", flush=True)
    done = Parallel(n_jobs=args.outer, verbose=10)(
        delayed(run_job)(name, seed, args.inner, args.overwrite) for name, seed in order)
    for path, status in done:
        print(status, path, flush=True)


if __name__ == "__main__":
    main()
