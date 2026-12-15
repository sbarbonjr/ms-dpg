"""Depth-model check over ten seeds, using the permutation function of the paper's experiments."""
from collections import defaultdict
from itertools import permutations
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier
from dpg_mtl.data import load_openml, split_60_20_20
from dpg_mtl.metrics import active_predicates
from dpg_mtl.predicates import quantile_edges
from dpg_mtl.sinks import extract_native_fractional_sinks
from experiments.postreg_permutation_and_graph import independently_permute_columns

def one(name, seed, version):
    ds = load_openml(name)
    xtr, ytr, *_ = split_60_20_20(ds.X, ds.Y, seed)
    if version == "independent":
        ytr = independently_permute_columns(ytr, 100_000 + seed)
    edges = quantile_edges(xtr, 32)
    m = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=1).fit(xtr, ytr)
    r = extract_native_fractional_sinks(m, "q32", edges)
    act = [active_predicates(g) for g in r.gains]
    by = defaultdict(list)
    for rec in r.path_records:
        if rec["mass"] > 0:
            by[rec["label"]].append((rec["mass"], rec["predicates"]))
    A, P, Q, Ds, LO, UP = [], [], [], [], [], []
    for a, b in permutations(range(ytr.shape[1]), 2):
        c = act[a] & act[b]
        mass = np.array([x[0] for x in by[b]])
        L = np.array([len(x[1]) for x in by[b]], float)
        h = np.array([sum(p in c for p in x[1]) for x in by[b]], float)
        spf = (mass * (h > 0)).sum() / mass.sum()
        q = (mass * h).sum() / (mass * L).sum()
        D = (mass * L).sum() / mass.sum()
        A.append(spf); P.append(1 - (1 - q) ** D); Q.append(q); Ds.append(D)
        LO.append((mass * np.divide(h, L, out=np.zeros_like(h), where=L > 0)).sum() / mass.sum())
        UP.append(min(1, (mass * h).sum() / mass.sum()))
    A, P, LO, UP = map(np.array, (A, P, LO, UP))
    return dict(dataset=name, seed=seed, version=version, actual=np.median(A), pred=np.median(P),
                rho=spearmanr(A, P).statistic, q=np.median(Q), D=np.median(Ds),
                sandwich_ok=bool(((LO <= A + 1e-12) & (A <= UP + 1e-12)).all()))

df = pd.DataFrame(Parallel(n_jobs=16)(delayed(one)(n, s, v) for n in ("emotions", "scene", "yeast")
                                      for s in range(10) for v in ("observed", "independent")))
df["err"] = (df.actual - df.pred).abs()
pd.set_option("display.width", 200)
print(df.groupby(["dataset", "version"])[["actual", "pred", "err", "rho", "q", "D"]].median().round(3))
print("max err", df.err.max().round(3), "min rho", df.rho.min().round(3), "sandwich ok everywhere", df.sandwich_ok.all())
print("rows passing criterion:", int(((df.err <= .05) & (df.rho >= .9)).sum()), "of", len(df))
print(df[(df.err > .05) | (df.rho < .9)].round(3).to_string())
