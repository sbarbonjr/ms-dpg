"""Runtime and size measurements for the ms-DPG / SPF complexity analysis.

1. Structural counts of the ms-DPG behind the emotions graph figure (seed 0, q32, in-bag).
2. Timing on yeast with all 14 labels, per stage, over several seeds:
   forest training, quantile edges, extraction (dpg_mtl.sinks, used by the experiments),
   explicit ms-DPG construction (dpg_mtl.msdpg), SPF for all ordered pairs with the
   per-pair tc() used in the experiments and with the one-pass MSDPG.spf_matrix().
3. Scaling of the two SPF routines with the number of labels L (yeast, first L labels).
All timings are wall-clock (time.perf_counter), single process, forests with n_jobs=1.
Outputs: results/complexity/{fig_counts.csv, yeast14_timing.csv, l_scaling.csv, ENV.txt}.
"""
from __future__ import annotations

import os
import platform
import time
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier

from dpg_mtl.data import load_openml, split_60_20_20
from dpg_mtl.metrics import tc
from dpg_mtl.msdpg import MSDPG
from dpg_mtl.predicates import quantile_edges
from dpg_mtl.sinks import extract_native_fractional_sinks

OUT = Path(__file__).resolve().parents[1] / "results" / "complexity"


def sizes(model, g: MSDPG) -> dict:
    nodes = sum(e.tree_.node_count for e in model.estimators_)
    leaves = sum(int((e.tree_.children_left == -1).sum()) for e in model.estimators_)
    lengths = np.array([len(t.predicates) for t in g.traces])
    pred_edges = sum(1 for a, b in g.graph.edges() if a[0] != "sink" and b[0] != "sink")
    sink_edges = g.graph.number_of_edges() - pred_edges
    return {"K": len(model.estimators_), "N_nodes": nodes, "R_leaves": leaves, "R_traces": len(g.traces),
            "S_total_trace_length": int(lengths.sum()), "mean_depth": lengths.mean(), "max_depth": lengths.max(),
            "P_predicate_nodes": len(g.predicate_nodes()), "E_transitions": pred_edges,
            "sink_edges": sink_edges, "labelsets": len({tuple(int(q >= .5) for q in t.probabilities)
                                                         for t in g.traces})}


def timed(fn):
    t0 = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - t0


def all_pairs_tc(ex, n):
    return {(a, b): tc(ex.path_records, ex.gains, a, b) for a, b in permutations(range(n), 2)}


def run(name, Y_cols, seed):
    ds = load_openml(name, all_labels=True)
    Xtr, Ytr, *_ = split_60_20_20(ds.X, ds.Y[:, Y_cols] if Y_cols is not None else ds.Y, seed)
    n = Ytr.shape[1]
    model, t_fit = timed(lambda: RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=1).fit(Xtr, Ytr))
    edges, t_edges = timed(lambda: quantile_edges(Xtr, 32))
    ex, t_extract = timed(lambda: extract_native_fractional_sinks(model, "q32", edges))
    g, t_msdpg = timed(lambda: MSDPG.from_native(model, mode="q32", edges=edges))
    spf_tc, t_tc = timed(lambda: all_pairs_tc(ex, n))
    spf_fast, t_fast = timed(lambda: g.spf_matrix())
    diff = max(abs(spf_fast[a, b] - v) for (a, b), v in spf_tc.items())
    row = {"dataset": name, "L": n, "seed": seed, "n_train": len(Xtr), "d": Xtr.shape[1],
           "t_fit": t_fit, "t_quantile_edges": t_edges, "t_extract_sinks": t_extract, "t_build_msdpg": t_msdpg,
           "t_spf_tc_all_pairs": t_tc, "t_spf_onepass": t_fast, "pairs": n * (n - 1),
           "records": len(ex.path_records), "max_abs_diff_spf": diff}
    row.update(sizes(model, g))
    return row


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    env = [f"python {platform.python_version()}", f"numpy {np.__version__}", f"scikit-learn {sklearn.__version__}",
           f"platform {platform.platform()}", f"cpu {platform.processor() or 'n/a'}", f"cores {os.cpu_count()}"]
    try:
        model_name = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
        env.append(f"cpu_model {model_name}")
    except (OSError, StopIteration):
        pass
    (OUT / "ENV.txt").write_text("\n".join(env) + "\n")
    print("\n".join(env))

    # 1. counts behind the emotions graph figure
    ds = load_openml("emotions")
    Xtr, Ytr, *_ = split_60_20_20(ds.X, ds.Y, 0)
    m = RandomForestClassifier(n_estimators=200, random_state=0, n_jobs=-1).fit(Xtr, Ytr)
    g = MSDPG.from_native(m, mode="q32", edges=quantile_edges(Xtr, 32))
    counts = {"dataset": "emotions", "seed": 0, "L": Ytr.shape[1], "d": Xtr.shape[1],
              "max_possible_predicates_d*32*2": Xtr.shape[1] * 32 * 2}
    counts.update(sizes(m, g))
    pd.DataFrame([counts]).to_csv(OUT / "fig_counts.csv", index=False)
    print(pd.Series(counts).to_string())

    # 2. yeast, all 14 labels
    rows = []
    for seed in range(5):
        rows.append(run("yeast", None, seed))
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "yeast14_timing.csv", index=False)

    # 3. scaling in L (seed 0, first L yeast labels by prevalence order of the dataset)
    rows = [run("yeast", list(range(L)), 0) for L in (2, 4, 7, 10, 14)]
    pd.DataFrame(rows).to_csv(OUT / "l_scaling.csv", index=False)
    for r in rows:
        print(r["L"], round(r["t_spf_tc_all_pairs"], 3), round(r["t_spf_onepass"], 3), r["R_traces"], r["S_total_trace_length"])


if __name__ == "__main__":
    main()
