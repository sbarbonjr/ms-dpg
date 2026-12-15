"""Exploratory (not in the protocol): what changes in the active sets of fixed native trees under permuted labels."""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from itertools import combinations
from sklearn.ensemble import RandomForestClassifier
from dpg_mtl.data import split_60_20_20
from experiments.additional_analyses import core
from experiments.additional_analyses.run import DATASETS, ROOT, load


def describe(c, G):
    act = core.active(G)
    w = np.concatenate([t.weight[t.leaves] for t in c.trees])
    share = np.asarray(c.M.T @ w) / w.sum()                       # share of the leaf mass on traces through each predicate
    shared = [act[a] & act[b] for a, b in combinations(range(c.n_labels), 2)]
    return dict(active=act.sum(1).mean(), shared=np.median([s.sum() for s in shared]),
                breadth=np.median([share[a].mean() for a in act if a.any()]),
                max_gain=np.median(G.max(1)))


def job(name, s):
    X, Y = load(name)
    Xtr, Ytr, *_ = split_60_20_20(X, Y, s)
    m = RandomForestClassifier(n_estimators=200, random_state=s, n_jobs=3).fit(Xtr, Ytr)
    c = core.compile_forest(m, core.quantile_edges(Xtr, 32))
    y = Ytr[np.random.default_rng(500_000 + s).permutation(len(Ytr))]
    v = core.refill(c, core.inbag_tables(c, Xtr), y)
    a, b = describe(c, core.gains(c)), describe(c, core.gains(c, v))
    return dict(dataset=name, **{k + "_obs": x for k, x in a.items()}, **{k + "_perm": x for k, x in b.items()})


f = pd.DataFrame(Parallel(n_jobs=10)(delayed(job)(d, s) for d in DATASETS for s in range(3))).groupby("dataset").median()
f.to_csv(ROOT / "results/additional_analyses/explore_fixed_null.csv")
print(f[sorted(f.columns)].round(4).to_string())
