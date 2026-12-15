"""Tables of PROTOCOL.md from results/additional_analyses/raw. Writes CSV files and prints them."""
from __future__ import annotations

import pickle
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, t as student, wilcoxon

from experiments.additional_analyses.run import DATASETS, RAW, ROOT

OUT = ROOT / "results" / "additional_analyses"
MODELS = ("native", "native_hp", "br")
MEASURES = ("spf", "spi", "spi_g", "tcov", "cont", "gwo", "jac", "wjac", "cos", "mdi", "phi")
PARITY = ("emotions", "yeast", "image", "genbase", "slashdot", "langlog")   # stored criterion: median gap <= .015


def off(m):
    return m[~np.eye(len(m), dtype=bool)]


def rho(x, y):
    x, y = off(x), off(y)
    return spearmanr(x, y).statistic if np.ptp(x) > 0 and np.ptp(y) > 0 else np.nan


def corrected_interval(values, ratio, level=.95):
    """Corrected resampled t interval (Nadeau and Bengio 2003) for the mean over repeated partitions."""
    v = np.asarray(values, float)
    half = student.ppf(.5 + level / 2, len(v) - 1) * np.sqrt((1 / len(v) + ratio) * v.var(ddof=1))
    return v.mean(), v.mean() - half, v.mean() + half


def exact(values, alternative):
    v = np.asarray(values, float)
    return float(wilcoxon(v, alternative=alternative, method="exact").pvalue) if np.any(v) else np.nan


def load():
    return {(d, s): pickle.loads((RAW / f"{d}__s{s}.pkl").read_bytes()) for d in DATASETS for s in range(10)
            if (RAW / f"{d}__s{s}.pkl").exists()}


def main():
    R = load()
    by = {d: [R[d, s] for s in range(10) if (d, s) in R] for d in DATASETS}
    by = {d: r for d, r in by.items() if r}
    print({d: len(r) for d, r in by.items()}, "largest check:", max(max(map(float, r["checks"].values())) for r in R.values()))
    show = lambda title, f, name: (f.to_csv(OUT / f"{name}.csv"), print(f"\n## {title}\n{f.round(3).to_string()}"))

    # Excess, with the benchmark as unit
    def excess(r, left, right, key="spf"):
        a, b = r["models"][left]["measures"][key], r["models"][right]["measures"][key]
        return float(np.median(off(a - b)))

    rows = []
    for d, rs in by.items():
        e = [excess(r, "native", "br") for r in rs]
        h = [excess(r, "native_hp", "br") for r in rs]
        ratio = rs[0]["n_test"] / rs[0]["n_train"]
        m, lo, hi = corrected_interval(e, ratio)
        mh, loh, hih = corrected_interval(h, ratio)
        rows.append(dict(dataset=d, native=np.median([np.median(off(r["models"]["native"]["measures"]["spf"])) for r in rs]),
                         br=np.median([np.median(off(r["models"]["br"]["measures"]["spf"])) for r in rs]),
                         excess=np.median(e), mean=m, lo=lo, hi=hi, equal_hp=np.median(h), hp_mean=mh, hp_lo=loh, hp_hi=hih,
                         br_sub=np.median([np.median(off(r["models"]["native_hp"]["measures"]["spf"] - r["br_sub"])) for r in rs])))
    table = pd.DataFrame(rows).set_index("dataset")
    show("SPF excess", table, "excess")
    tests = {}
    for column in ("excess", "equal_hp", "br_sub"):
        tests[column, "all"] = exact(table[column], "greater")
        tests[column, "parity"] = exact(table[column][[d for d in PARITY if d in table.index]], "greater")
    print("exact one-sided Wilcoxon over benchmarks", {k: round(v, 4) for k, v in tests.items()})
    pd.Series({"|".join(k): v for k, v in tests.items()}).to_csv(OUT / "benchmark_tests.csv")

    # Q1b
    for target in ("ko", "ko_c"):
        rows = []
        for d, rs in by.items():
            for model in MODELS:
                row = dict(dataset=d, model=model)
                for m in MEASURES:
                    row[m] = np.nanmedian([rho(r["models"][model]["measures"][m], r["models"][model]["knockout"][target]) for r in rs])
                rows.append(row)
        f = pd.DataFrame(rows).set_index(["model", "dataset"]).sort_index(level=0, sort_remaining=False)
        show(f"Spearman with {target}", f, f"knockout_{target}")
        show(f"Spearman with {target}: median over benchmarks", f.groupby(level=0).median(), f"knockout_{target}_median")
        for model in MODELS:
            g = f.loc[model]
            line = {m: (round(float(np.nanmedian(g.spf - g[m])), 3), int((g.spf > g[m]).sum()),
                        round(exact((g.spf - g[m]).dropna(), "two-sided"), 3)) for m in MEASURES if m != "spf"}
            print(f"{target} {model}: SPF minus measure (median, benchmarks won, p)", line)

    # Q1c
    rows = []
    for d, rs in by.items():
        for m in MEASURES:
            native = [r["models"]["native"]["measures"] for r in rs]
            stab = np.nanmean([rho(a[m], b[m]) for a, b in combinations(native, 2)])
            rows.append(dict(dataset=d, measure=m, with_spf=np.nanmedian([rho(x[m], x["spf"]) for x in native]), stability=stab,
                             excess=np.median([excess(r, "native", "br", m) for r in rs]),
                             equal_hp=np.median([excess(r, "native_hp", "br", m) for r in rs]),
                             native=np.median([np.median(off(x[m])) for x in native]),
                             br=np.median([np.median(off(r["models"]["br"]["measures"][m])) for r in rs]),
                             positive=sum(excess(r, "native", "br", m) > 0 for r in rs)))
    f = pd.DataFrame(rows)
    f.to_csv(OUT / "measures_real.csv", index=False)
    for c in ("with_spf", "stability", "excess", "equal_hp", "native", "br", "positive"):
        print(f"\n## {c}\n", f.pivot(index="dataset", columns="measure", values=c).loc[list(by), list(MEASURES)].round(3).to_string())

    # Q3
    rows = []
    for d, rs in by.items():
        row = dict(dataset=d, observed=np.median([excess(r, "native_hp", "br") for r in rs]))
        for v in ("joint", "independent"):
            row[f"excess_{v}"] = np.median([np.median(off(r["nulls"][v, "native_hp"] - r["nulls"][v, "br"])) for r in rs])
            for k in ("native_hp", "br"):
                row[f"{k}_{v}"] = np.median([np.median(off(r["nulls"][v, k])) for r in rs])
        for k in ("native_hp", "br"):
            row[f"{k}_obs"] = np.median([np.median(off(r["models"][k]["measures"]["spf"])) for r in rs])
        rows.append(row)
    f = pd.DataFrame(rows).set_index("dataset")
    show("Refit nulls at equal hyperparameters", f, "refit_nulls")
    print("tests", {c: round(exact(f[c], "greater"), 4) for c in ("observed", "excess_joint", "excess_independent")},
          "observed minus joint, two-sided", round(exact(f.observed - f.excess_joint, "two-sided"), 4))
    rows = []
    for d, rs in by.items():
        for k in MODELS:
            obs, mean, above, z = [], [], [], []
            for r in rs:
                o, draws = r["models"][k]["measures"]["spf"], r["models"][k]["fixed_null"]
                mask = ~np.eye(len(o), dtype=bool)
                o, draws = o[mask], draws[:, mask]
                obs.append(np.median(o)); mean.append(np.median(draws.mean(0)))
                above.append(np.mean(o > draws.max(0)))
                sd = draws.std(0, ddof=1)
                z.append(np.median((o - draws.mean(0))[sd > 1e-6] / sd[sd > 1e-6]) if (sd > 1e-6).any() else np.nan)
            rows.append(dict(dataset=d, model=k, observed=np.median(obs), null=np.median(mean),
                             delta=np.median(np.array(obs) - np.array(mean)), above=np.mean(above), z=np.nanmedian(z)))
    f = pd.DataFrame(rows).set_index(["dataset", "model"])
    show("Fixed-structure null", f.unstack(), "fixed_null")

    # Q4
    rows = []
    for d, rs in by.items():
        for k in MODELS:
            acc = {x: [] for x in ("rho", "abs", "top5", "direction", "abs_val_test", "rho_val_test", "abs_spi", "rho_spi")}
            for r in rs:
                m = r["models"][k]
                a, b, v = m["measures"]["spf"], m["test"]["spf"], m["val"]["spf"]
                acc["rho"].append(rho(a, b)); acc["abs"].append(np.median(np.abs(off(a - b))))
                acc["abs_val_test"].append(np.median(np.abs(off(v - b)))); acc["rho_val_test"].append(rho(v, b))
                acc["abs_spi"].append(np.median(np.abs(off(m["measures"]["spi"] - m["test"]["spi"]))))
                acc["rho_spi"].append(rho(m["measures"]["spi"], m["test"]["spi"]))
                top = lambda q: set(np.argsort(-off(q), kind="stable")[:5])
                acc["top5"].append(len(top(a) & top(b)) / 5)
                da, db = a - a.T, b - b.T
                use = np.triu(np.abs(np.nan_to_num(da)) > .02, 1)
                acc["direction"].append(np.mean(np.sign(da[use]) == np.sign(db[use])) if use.any() else np.nan)
            rows.append(dict(dataset=d, model=k, **{x: np.nanmedian(y) for x, y in acc.items()}))
    f = pd.DataFrame(rows).set_index(["model", "dataset"])
    show("In-bag against test", f, "heldout")
    pairs = []
    for d, rs in by.items():
        for r in rs:
            for k in MODELS:
                a, b = r["models"][k]["measures"]["spf"], r["models"][k]["test"]["spf"]
                pairs += [dict(dataset=d, repetition=r["repetition"], model=k, source=i, target=j, inbag=a[i, j], test=b[i, j])
                          for i in range(len(a)) for j in range(len(a)) if i != j]
    pd.DataFrame(pairs).to_csv(OUT / "heldout_pairs.csv", index=False, float_format="%.6g")
    g = pd.DataFrame([dict(dataset=d, inbag=np.median([excess(r, "native", "br") for r in rs]),
                           test=np.median([np.median(off(r["models"]["native"]["test"]["spf"] - r["models"]["br"]["test"]["spf"])) for r in rs]),
                           inbag_hp=np.median([excess(r, "native_hp", "br") for r in rs]),
                           test_hp=np.median([np.median(off(r["models"]["native_hp"]["test"]["spf"] - r["models"]["br"]["test"]["spf"])) for r in rs]))
                      for d, rs in by.items()]).set_index("dataset")
    show("Excess on test masses", g, "heldout_excess")
    rows = []
    for d, rs in by.items():
        acc = {"predicted": [], "observed": [], "separating": []}
        for r in rs:
            l = r["models"]["native"]["lift"]
            for key in ("predicted", "observed"):
                same = weight = sep = 0.0
                for a, b in combinations(range(r["n_labels"]), 2):
                    c = l["active"][a] & l["active"][b]
                    A, B = l["inbag"][c][:, [a, b]] > 1, l[f"test_{key}"][c][:, [a, b]]
                    ok = np.isfinite(B).all(1)
                    w = l["W"][c]
                    cls = lambda q: q.sum(1)
                    same += (w * ok * (cls(A) == cls(B > 1)) ).sum(); weight += (w * ok).sum()
                    sep += (w * (cls(A) == 1)).sum()
                acc[key].append(same / weight if weight else np.nan)
            acc["separating"].append(sep / sum(l["W"][l["active"][a] & l["active"][b]].sum() for a, b in combinations(range(r["n_labels"]), 2)))
        rows.append(dict(dataset=d, **{k: np.nanmedian(v) for k, v in acc.items()}))
    show("Lift class agreement, in-bag against test", pd.DataFrame(rows).set_index("dataset"), "heldout_lift")

    # Q5
    rows = []
    for d, rs in by.items():
        med = lambda *k: np.median([r["proba"][k[0]][k[1]] for r in rs])
        rows.append(dict(dataset=d, f1_native=med("native", "f1"), f1_br=med("br", "f1"), brier_native=med("native", "brier"), brier_br=med("br", "brier"),
                         ll_native=med("native", "logloss"), ll_br=med("br", "logloss"), diff=med("native|br", "abs_diff"),
                         diff_rand=med("native|native2", "abs_diff"), prev=med("native|br", "prevalence_diff"),
                         prev_rand=med("native|native2", "prevalence_diff"),
                         brier_hp=med("native_hp", "brier"),
                         brier_gap=np.median([r["proba"]["native"]["brier"] - r["proba"]["br"]["brier"] for r in rs]),
                         br_worse=sum(r["proba"]["br"]["brier"] > r["proba"]["native"]["brier"] for r in rs)))
    show("Probabilities", pd.DataFrame(rows).set_index("dataset"), "probabilities")

    # Q6
    rows = [dict(dataset=d, model=k, **{x: np.median([r["models"][k]["size"][x] for r in rs]) for x in by[d][0]["models"][k]["size"]})
            for d, rs in by.items() for k in MODELS]
    f = pd.DataFrame(rows).set_index(["dataset", "model"])
    show("Size", f, "size")


if __name__ == "__main__":
    main()
