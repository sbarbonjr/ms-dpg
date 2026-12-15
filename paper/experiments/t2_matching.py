"""Pre-registered T2 robust predicate-matching experiment."""

from __future__ import annotations

import argparse
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd

from dpg_mtl.data import load_openml, random_split_60_20_20, split_60_20_20
from dpg_mtl.generators import generate
from dpg_mtl.metrics import tc
from dpg_mtl.models import fit_matched
from dpg_mtl.predicates import quantile_edges
from dpg_mtl.sinks import extract_br_fractional_sinks, extract_native_fractional_sinks


def bootstrap_ci(values, rng, n=10_000):
    values = np.asarray(values, dtype=float)
    samples = rng.choice(values, size=(n, len(values)), replace=True)
    medians = np.median(samples, axis=1)
    return np.percentile(medians, [2.5, 97.5])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="results")
    parser.add_argument("--datasets", nargs="+", default=["G1", "G2", "G3", "G4", "G5", "emotions", "scene", "yeast"])
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    raw_path = output / "t2_matching.csv"
    rows = pd.read_csv(raw_path).to_dict("records") if raw_path.exists() else []
    completed = {(row["dataset"], int(row["seed"])) for row in rows}
    real_cache = {}
    for dataset in args.datasets:
        if dataset.startswith("G"):
            real = False
        else:
            real = True
            real_cache[dataset] = load_openml(dataset)
        for seed in args.seeds:
            if (dataset, seed) in completed:
                continue
            if real:
                ds = real_cache[dataset]
                split = split_60_20_20(ds.X, ds.Y, seed)
            else:
                X, Y = generate(dataset, seed)
                split = random_split_60_20_20(X, Y, seed)
            X_train, Y_train, X_val, Y_val, _, _ = split
            native, br, parameters = fit_matched(X_train, Y_train, X_val, Y_val, seed)
            for mode in ("round6", "q16", "q32"):
                edges = None if mode == "round6" else quantile_edges(X_train, int(mode[1:]))
                native_result = extract_native_fractional_sinks(native, mode, edges)
                br_result = extract_br_fractional_sinks(br, mode, edges)
                for source, target in permutations(range(Y_train.shape[1]), 2):
                    native_tc = tc(native_result.path_records, native_result.gains, source, target)
                    br_tc = tc(br_result.path_records, br_result.gains, source, target)
                    rows.append({"dataset": dataset, "seed": seed, "source": source, "target": target,
                                 "mode": mode, "tc_native": native_tc, "tc_br": br_tc,
                                 "excess": native_tc - br_tc, "br_parameters": repr(parameters)})
            pd.DataFrame(rows).to_csv(raw_path, index=False)
    raw = pd.DataFrame(rows)
    summary = []
    rng = np.random.default_rng(10_000)
    for (dataset, mode), block in raw.groupby(["dataset", "mode"]):
        scopes = {"all_pairs": block}
        if dataset == "G1":
            scopes["planted_0_to_1"] = block[(block.source == 0) & (block.target == 1)]
            scopes["planted_1_to_0"] = block[(block.source == 1) & (block.target == 0)]
        for scope, scope_block in scopes.items():
            by_seed = scope_block.groupby("seed").excess.median().to_numpy()
            lower, upper = bootstrap_ci(by_seed, rng)
            summary.append({"dataset": dataset, "mode": mode, "scope": scope,
                            "median_excess": np.median(by_seed), "ci_lower": lower,
                            "ci_upper": upper, "n_seeds": len(by_seed)})
    pd.DataFrame(summary).to_csv(output / "t2_summary.csv", index=False)


if __name__ == "__main__":
    main()
