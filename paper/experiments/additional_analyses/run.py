"""Benchmarks of PROTOCOL.md (Q1b-Q6): one resumable job per dataset and repetition."""
from __future__ import annotations

import argparse
import pickle
import time
from itertools import product
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.multioutput import MultiOutputClassifier

from dpg_mtl.data import split_60_20_20
from dpg_mtl.msdpg import MSDPG
from experiments.additional_analyses import core
from experiments.permutation_controls import jointly_permute_rows
from experiments.postreg_permutation_and_graph import independently_permute_columns
from experiments.robustness.run import DATASETS, load, stored

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "results" / "additional_analyses" / "raw"
PERMUTATIONS = 20


def positive_probability(model, X, binary_relevance):
    proba = model.predict_proba(X)
    classes = [f.classes_ for f in model.estimators_] if binary_relevance else model.classes_
    out = np.zeros((len(X), len(proba)))
    for l, (p, c) in enumerate(zip(proba, classes)):
        k = np.flatnonzero(np.asarray(c) == 1)
        out[:, l] = p[:, k[0]] if len(k) else 0.0
    return out


def off(m):
    return m[~np.eye(len(m), dtype=bool)]


def run_job(name, seed, jobs, overwrite=False):
    path = RAW / f"{name}__s{seed}.pkl"
    if path.exists() and not overwrite:
        return f"{path.name} skipped"
    start = time.time()
    X, Y = load(name)
    Xtr, Ytr, Xv, Yv, Xte, Yte = split_60_20_20(X, Y, seed)
    edges = core.quantile_edges(Xtr, 32)
    (depth, leaf, features), f1_native, f1_br, stored_excess = stored(name, seed)
    hp = dict(max_depth=depth, min_samples_leaf=leaf, max_features=features)

    def forest(state=seed, **kw):
        return RandomForestClassifier(n_estimators=200, random_state=state, n_jobs=jobs, **kw)

    def br(y):
        return MultiOutputClassifier(forest(**hp)).fit(Xtr, y)

    models = {"native": forest().fit(Xtr, Ytr), "native_hp": forest(**hp).fit(Xtr, Ytr), "br": br(Ytr)}
    native2 = forest(seed + 1000).fit(Xtr, Ytr)
    L = Ytr.shape[1]
    rec = {"dataset": name, "repetition": seed, "n_labels": L, "n_train": len(Xtr), "n_test": len(Xte),
           "prevalence": Ytr.mean(0), "models": {}, "nulls": {}, "checks": {}}

    # Q5
    proba = {k: positive_probability(m, Xte, k == "br") for k, m in models.items()}
    proba["native2"] = positive_probability(native2, Xte, False)
    rec["proba"] = {}
    for k, p in proba.items():
        q = np.clip(p, .005, .995)
        rec["proba"][k] = {"brier": float(((p - Yte) ** 2).mean()),
                           "logloss": float(-(Yte * np.log(q) + (1 - Yte) * np.log(1 - q)).mean()),
                           "f1": float(f1_score(Yte, (p > .5).astype(int), average="macro", zero_division=0))}
    for a, b in (("native", "br"), ("native", "native2"), ("native_hp", "br")):
        rec["proba"][f"{a}|{b}"] = {"abs_diff": float(np.abs(proba[a] - proba[b]).mean()),
                                    "prevalence_diff": float(np.abs(proba[a].mean(0) - proba[b].mean(0)).mean())}

    f1 = {k: float(f1_score(Yte, models[k].predict(Xte), average="macro", zero_division=0)) for k in ("native", "br")}
    phi = np.abs(np.corrcoef(Ytr.T))
    rng = np.random.default_rng(400_000 + seed)
    for k, m in models.items():
        c = core.compile_forest(m, edges, k == "br")
        G = core.gains(c)
        act = core.active(G)
        hits = core.shared_hits(c, act)
        mass = core.leaf_mass(c)
        out = {"measures": {**core.flow_measures(c, mass, act, G, hits=hits), **core.overlap_measures(c, G, act), "phi": phi}}
        # Q4
        for part, data in (("val", Xv), ("test", Xte)):
            w = core.routed_weights(c, data)
            held = core.flow_measures(c, core.leaf_mass(c, w), act, G, hits=hits)
            out[part] = {q: held[q] for q in ("spf", "spi")}
            if part == "test" and k == "native":
                used, inbag, W = core.lift_classes(c, act)
                _, predicted, _ = core.lift_classes(c, act, weights=w)
                _, observed, _ = core.lift_classes(c, act, X=Xte, Y=Yte)
                out["lift"] = {"active": act[:, used], "inbag": inbag, "test_predicted": predicted,
                               "test_observed": observed, "W": W}
        # Q6
        out["size"] = {"trees": len(c.trees), "nodes": int(sum(len(t.left) for t in c.trees)),
                       "leaves": int(len(c.length)), "trace_length": float(np.average(c.length, weights=mass.sum(1))),
                       "occurrences": int(c.length.sum()), "predicates": len(c.keys),
                       "active": float(act.sum(1).mean()), "gain_positive": float((G > 0).sum(1).mean())}
        # Q1b
        out["knockout"] = core.knockout(c, Xte, act)
        # Q3, fixed structure
        draws, check = core.fixed_structure_null(c, Xtr, Ytr, PERMUTATIONS, rng)
        out["fixed_null"] = draws
        rec["checks"][f"refill_{k}"] = check
        rec["models"][k] = out
        if seed == 0:                                # equality with the reference implementation
            build = MSDPG.from_binary_relevance if k == "br" else MSDPG.from_native
            reference = build(m, mode="q32", edges=edges).spf_matrix()
            rec["checks"][f"msdpg_{k}"] = float(np.nanmax(np.abs(reference - out["measures"]["spf"])))
            rec["checks"][f"knock_base_{k}"] = float(np.abs(
                core.predict_knocked(c, Xte, np.zeros(len(c.keys), bool)) - proba[k]).max())
        del c, mass, hits
    c = core.compile_forest(models["br"], edges, True, max_trees=200 // L)
    G = core.gains(c)
    rec["br_sub"] = core.flow_measures(c, core.leaf_mass(c), core.active(G), only_spf=True)["spf"]

    # Q3, refit nulls at equal hyperparameters
    for version, y in (("joint", jointly_permute_rows(Ytr, 200_000 + seed)),
                       ("independent", independently_permute_columns(Ytr, 100_000 + seed))):
        for k, m in (("native_hp", forest(**hp).fit(Xtr, y)), ("br", br(y))):
            c = core.compile_forest(m, edges, k == "br")
            G = core.gains(c)
            rec["nulls"][version, k] = core.flow_measures(c, core.leaf_mass(c), core.active(G), only_spf=True)["spf"]

    spf = {k: rec["models"][k]["measures"]["spf"] for k in models}
    rec["checks"].update(f1_native=abs(f1["native"] - f1_native), f1_br=abs(f1["br"] - f1_br),
                         excess=abs(float(np.median(off(spf["native"] - spf["br"]))) - stored_excess))
    rec["seconds"] = time.time() - start
    RAW.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps(rec))
    tmp.replace(path)
    return f"{path.name} {rec['seconds']:.0f}s max check {max(rec['checks'].values()):.2e}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", nargs="+", default=list(DATASETS))
    p.add_argument("--repetitions", nargs="+", type=int, default=list(range(10)))
    p.add_argument("--outer", type=int, default=10)
    p.add_argument("--inner", type=int, default=3)
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    order = sorted(product(a.datasets, a.repetitions), key=lambda j: j[0] != "slashdot")
    for message in Parallel(n_jobs=a.outer, return_as="generator_unordered")(
            delayed(run_job)(n, s, a.inner, a.overwrite) for n, s in order):
        print(message, flush=True)


if __name__ == "__main__":
    main()
