"""Binary SPF versus graded variants that score the degree of sharing within each trace.

SPF counts the B-mass of a trace in full once the trace contains one predicate in C_{A,B}.
The graded variants weight that mass by the share of the trace that is shared:

    act:  |P(p) & C_AB| / |P(p) & Act_B|   (0 when p holds no predicate active for B)
    len:  |P(p) & C_AB| / |P(p)|           (diluted by inactive predicates and depth)

Run on the synthetic scenarios (pair 0 -> 1) and on the real benchmarks (native, native
at BR hyperparameters, BR; all ordered pairs).  Outputs go to results/spf_graded_*.csv.
"""
from __future__ import annotations

import ast
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import kendalltau, spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.multioutput import MultiOutputClassifier

from dpg_mtl.data import load_openml, random_split_60_20_20, split_60_20_20
from dpg_mtl.generators import generate
from dpg_mtl.metrics import active_predicates
from dpg_mtl.predicates import quantile_edges
from dpg_mtl.sinks import extract_br_fractional_sinks, extract_native_fractional_sinks

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("emotions", "scene", "yeast")


def spf_variants(records, gains, source, target):
    act_a, act_b = active_predicates(gains[source]), active_predicates(gains[target])
    shared = act_a & act_b
    total = binary = act = length = 0.0
    for r in records:
        if r["label"] != target:
            continue
        preds = set(r["predicates"])
        m = r["mass"]
        n_shared = len(preds & shared)
        n_act = len(preds & act_b)
        total += m
        binary += m * (n_shared > 0)
        act += m * (n_shared / n_act if n_act else 0.0)
        length += m * (n_shared / len(preds) if preds else 0.0)
    if total == 0:
        return dict(spf=0.0, spf_act=0.0, spf_len=0.0)
    return dict(spf=binary / total, spf_act=act / total, spf_len=length / total)


def run_synthetic(gen, seed):
    X, Y = generate(gen, seed)
    Xtr, Ytr, *_ = random_split_60_20_20(X, Y, seed)
    m = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=1).fit(Xtr, Ytr)
    r = extract_native_fractional_sinks(m, "q32", quantile_edges(Xtr, 32))
    return dict(generator=gen, seed=seed, **spf_variants(r.path_records, r.gains, 0, 1))


def run_real(name, seed, br_params):
    ds = load_openml(name)
    Xtr, Ytr, *_ = split_60_20_20(ds.X, ds.Y, seed)
    depth, leaf, features = br_params
    hp = dict(max_depth=depth, min_samples_leaf=leaf, max_features=features)
    models = {
        "native": RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=1),
        "native_hp": RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=1, **hp),
        "br": MultiOutputClassifier(RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=1, **hp)),
    }
    edges = quantile_edges(Xtr, 32)
    rows = []
    for kind, model in models.items():
        model.fit(Xtr, Ytr)
        r = (extract_br_fractional_sinks(model, "q32", edges) if kind == "br"
             else extract_native_fractional_sinks(model, "q32", edges))
        for a, b in permutations(range(Ytr.shape[1]), 2):
            rows.append(dict(dataset=name, seed=seed, model=kind, source=a, target=b,
                             **spf_variants(r.path_records, r.gains, a, b)))
    return rows


def main():
    syn = Parallel(n_jobs=30)(delayed(run_synthetic)(g, s) for g in ("G1", "G2", "G3", "G4", "G5")
                              for s in range(10))
    syn = pd.DataFrame(syn)
    syn.to_csv(ROOT / "results" / "spf_graded_synthetic.csv", index=False)

    t4 = pd.read_csv(ROOT / "results" / "t4_real.csv")
    params = t4.groupby(["dataset", "seed"]).br_parameters.first().map(ast.literal_eval).to_dict()
    real = Parallel(n_jobs=30)(delayed(run_real)(n, s, params[(n, s)]) for n in DATASETS for s in range(10))
    real = pd.DataFrame([row for rows in real for row in rows])
    real.to_csv(ROOT / "results" / "spf_graded_real.csv", index=False)

    cols = ["spf", "spf_act", "spf_len"]
    print("synthetic medians (pair 0 -> 1)")
    print(syn.groupby("generator")[cols].median().round(3))
    med = syn.groupby("generator")[cols].median()
    for c in cols[1:]:
        print(c, "Kendall tau vs spf over seeds:", round(kendalltau(syn.spf, syn[c]).statistic, 3),
              "| scenario ordering:", list(med[c].sort_values().index))
    print("\nreal: median over pairs and seeds")
    print(real.groupby(["dataset", "model"])[cols].median().round(3))
    print("\nreal: Spearman between spf and graded variants across pairs (median over seeds)")
    for c in cols[1:]:
        rho = real.groupby(["dataset", "model", "seed"]).apply(
            lambda d: spearmanr(d.spf, d[c]).statistic).groupby(["dataset", "model"]).median()
        print(c); print(rho.round(3))
    print("\nreal: share of native_hp > br pairs, per variant")
    piv = real.pivot_table(index=["dataset", "seed", "source", "target"], columns="model", values=cols)
    for c in cols:
        print(c, (piv[c]["native_hp"] > piv[c]["br"]).groupby("dataset").mean().round(3).to_dict())


if __name__ == "__main__":
    main()
