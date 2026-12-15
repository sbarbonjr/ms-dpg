"""Scenarios D1-D7 of PROTOCOL.md (Q1a, Q2): all measures for the pair 0 -> 1, native and BR forests."""
from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import norm
from sklearn.ensemble import RandomForestClassifier
from sklearn.multioutput import MultiOutputClassifier

from dpg_mtl.data import random_split_60_20_20
from dpg_mtl.generators import generate
from experiments.additional_analyses import core
from experiments.additional_analyses.run import ROOT


def finish(X, y0, y1, rng):
    Y = np.column_stack((y0, y1, X[:, 10] > 0, X[:, 11] > 0.3)).astype(int)
    return X, Y ^ (rng.random(Y.shape) < 0.05)


def mass_share(share, seed, n=1500, d=50):
    """D6: a fraction `share` of the positives of y1 satisfies the condition that decides y0."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    q = share / 2
    X[:, 0] = rng.random(n) < q
    X[:, 1] = rng.random(n) < (.5 - q) / (1 - q)
    s, u = X[:, 0] > .5, X[:, 1] > .5
    return finish(X, s, s | u, rng)


def degree(k, seed, n=1500, d=50):
    """D7: every positive of y1 satisfies the shared condition and k private ones."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    t = norm.ppf(1 - .5 ** (1 / k))
    y1 = X[:, 0] > 0
    for i in range(1, k + 1):
        y1 = y1 & (X[:, i] > t)
    return finish(X, (X[:, 0] > 0) & (X[:, 9] > 0), y1, rng)


def job(scenario, value, seed):
    if scenario == "D6":
        X, Y = mass_share(value, seed)
    elif scenario == "D7":
        X, Y = degree(value, seed)
    else:
        X, Y = generate("G" + scenario[1], seed)
    Xtr, Ytr, _, _, Xte, _ = random_split_60_20_20(X, Y, seed)
    edges = core.quantile_edges(Xtr, 32)
    rows = []
    for kind in ("native", "br"):
        base = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=1)
        model = (MultiOutputClassifier(base) if kind == "br" else base).fit(Xtr, Ytr)
        c = core.compile_forest(model, edges, kind == "br")
        G = core.gains(c)
        act = core.active(G)
        m = {**core.flow_measures(c, core.leaf_mass(c), act, G), **core.overlap_measures(c, G, act),
             **core.knockout(c, Xte, act), "phi": np.abs(np.corrcoef(Ytr.T))}
        rows.append({"scenario": scenario, "value": value, "repetition": seed, "model": kind,
                     "active_0": int(act[0].sum()), "active_1": int(act[1].sum()), "shared": int((act[0] & act[1]).sum()),
                     **{k: float(v[0, 1]) for k, v in m.items()},
                     **{k + "_rev": float(v[1, 0]) for k, v in m.items()}})
    return rows


def main():
    jobs = [(d, 0, s) for d in ("D1", "D2", "D3", "D4", "D5") for s in range(10)]
    jobs += [("D6", v, s) for v in (.1, .2, .4, .6, .8, .9) for s in range(10)]
    jobs += [("D7", k, s) for k in (1, 2, 3, 4) for s in range(10)]
    rows = Parallel(n_jobs=30)(delayed(job)(*j) for j in jobs)
    frame = pd.DataFrame([r for rs in rows for r in rs])
    out = ROOT / "results" / "additional_analyses"
    out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out / "synthetic.csv", index=False)
    columns = ["spf", "spi", "spi_g", "tcov", "cont", "gwo", "jac", "wjac", "cos", "mdi", "phi", "ko", "ko_c", "active_0", "active_1", "shared"]
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(frame.groupby(["model", "scenario", "value"])[columns].median().round(3))


if __name__ == "__main__":
    main()
