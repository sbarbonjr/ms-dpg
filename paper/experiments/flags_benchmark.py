"""Exploratory: the T4 native-vs-BR protocol on the multi-label flags data (not registered)."""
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

from dpg_mtl.data import split_60_20_20
from dpg_mtl.metrics import tc
from dpg_mtl.models import GRID, macro_f1
from dpg_mtl.predicates import quantile_edges
from dpg_mtl.sinks import extract_br_fractional_sinks, extract_native_fractional_sinks
from experiments.flags_illustration import load_flags

OUT = Path(__file__).resolve().parents[1] / "results" / "flags_benchmark"


def run(seed):
    X, Y, _ = load_flags()
    Xtr, Ytr, Xv, Yv, Xte, Yte = split_60_20_20(X, Y, seed)
    native = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=1).fit(Xtr, Ytr)
    f_nat = macro_f1(Yv, native.predict(Xv))
    best = None
    for depth, leaf, feat in GRID:
        br = MultiOutputClassifier(RandomForestClassifier(n_estimators=200, random_state=seed, max_depth=depth,
                                                          min_samples_leaf=leaf, max_features=feat, n_jobs=1)).fit(Xtr, Ytr)
        gap = abs(macro_f1(Yv, br.predict(Xv)) - f_nat)
        if best is None or gap < best[0]:
            best = (gap, br, (depth, leaf, feat))
    _, br, (depth, leaf, feat) = best
    nat_hp = RandomForestClassifier(n_estimators=200, random_state=seed, max_depth=depth, min_samples_leaf=leaf,
                                    max_features=feat, n_jobs=1).fit(Xtr, Ytr)
    edges = quantile_edges(Xtr, 32)
    r = {"native": extract_native_fractional_sinks(native, "q32", edges),
         "hp": extract_native_fractional_sinks(nat_hp, "q32", edges),
         "br": extract_br_fractional_sinks(br, "q32", edges)}
    ex, ex_hp, spf_nat = [], [], []
    for a, b in permutations(range(Y.shape[1]), 2):
        v = {k: tc(x.path_records, x.gains, a, b) for k, x in r.items()}
        ex.append(v["native"] - v["br"]); ex_hp.append(v["hp"] - v["br"]); spf_nat.append(v["native"])
    f1 = lambda m: f1_score(Yte, m.predict(Xte), average="macro", zero_division=0)
    return {"seed": seed, "excess": np.median(ex), "excess_equal_hp": np.median(ex_hp),
            "median_spf_native": np.median(spf_nat), "native_f1": f1(native), "br_f1": f1(br)}


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(Parallel(n_jobs=10)(delayed(run)(s) for s in range(10)))
    df["f1_gap"] = (df.native_f1 - df.br_f1).abs()
    df.to_csv(OUT / "seeds.csv", index=False)
    print(df.round(3).to_string(index=False))
    print("median excess", round(df.excess.median(), 3), "IQR", df.excess.quantile([.25, .75]).round(3).tolist(),
          "| equal HP", round(df.excess_equal_hp.median(), 3), "| F1 gap", round(df.f1_gap.median(), 4),
          "| positive seeds", (df.excess > 0).mean(), "| wilcoxon p", round(wilcoxon(df.excess, alternative="greater").pvalue, 5))
