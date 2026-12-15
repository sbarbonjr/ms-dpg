"""LaTeX rows of the tables of the additional analyses, written from the stored results."""
from __future__ import annotations

import numpy as np
import pandas as pd

from experiments.additional_analyses.analyze import MEASURES, OUT
from experiments.additional_analyses.figures import ORDER
from experiments.additional_analyses.run import ROOT

TABLES = ROOT / "generated" / "tables"
NAME = {"spf": "SPF", "spi": "SPI", "spi_g": "SPI, gain-weighted", "tcov": "Trace coverage", "cont": "Containment",
        "gwo": "Gain overlap", "jac": "Jaccard", "wjac": "Weighted Jaccard", "cos": "Gain cosine", "mdi": "MDI cosine", "phi": "$|\\phi|$"}


def num(x, digits=2):
    if not np.isfinite(x):
        return "--"
    s = f"{abs(x):.{digits}f}"
    s = s[1:] if s.startswith("0") else s
    return f"$-${s}" if x < 0 and float(s) != 0 else s


def write(name, rows):
    (TABLES / f"{name}.tex").write_text("\n".join(" & ".join(r) + r"\\" for r in rows) + "\n")


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    excess = pd.read_csv(OUT / "excess.csv", index_col=0)
    proba = pd.read_csv(OUT / "probabilities.csv", index_col=0)
    gap = pd.read_csv(ROOT / "results/robustness/parity_summary.csv", index_col=0)
    meta = {"emotions": (593, 72, "6", 1.87), "scene": (2407, 294, "6", 1.07), "yeast": (2417, 103, "8 (14)", 3.55), "image": (2000, 135, "5", 1.24),
            "birds": (645, 259, "8 (19)", .73), "genbase": (662, 112, "8 (27)", .90), "enron": (1702, 1001, "8 (53)", 2.30),
            "slashdot": (3782, 1079, "8 (22)", .87), "langlog": (1460, 998, "8 (75)", .53)}
    rows = []
    for d in ORDER:
        e, p, g = excess.loc[d], proba.loc[d], gap.loc[d]
        n, m, L, c = meta[d]
        mark = "$^\\dagger$" if g.median_abs_gap > .015 else ""
        rows.append([d, f"{n:,}", f"{m:,}", L.split()[0], num(e["native"]), num(e["br"]), f"{num(e.excess)} [{num(e.lo)}, {num(e.hi)}]",
                     num(e.equal_hp), num(e.br_sub), num(g.median_abs_gap, 3) + mark, f"{num(p.brier_native, 3)}/{num(p.brier_br, 3)}"])
    write("real", rows)

    ko, koc = (pd.read_csv(OUT / f"knockout_{k}.csv", index_col=[0, 1]).loc["native"] for k in ("ko", "ko_c"))
    real = pd.read_csv(OUT / "measures_real.csv")
    piv = lambda c: real.pivot(index="dataset", columns="measure", values=c).loc[ORDER]
    with_spf, stability, exc = piv("with_spf"), piv("stability"), piv("excess")
    directional = {"spf", "spi", "spi_g", "tcov", "cont", "gwo"}
    rows = []
    for m in MEASURES:
        better = lambda f: "--" if m == "spf" else str(int((f[m] > f.spf).sum()))
        rng = "--" if m == "spf" else f"{num(with_spf[m].min())} to {num(with_spf[m].max())}"
        rows.append([NAME[m], "yes" if m in directional else "no", num(ko[m].median()), better(ko), num(koc[m].median()), better(koc),
                     rng, num(stability[m].median()), "--" if m == "phi" else str(int((exc[m] > 0).sum()))])
    write("measures", rows)

    for key, f in (("knockout", ko), ("knockout_c", koc)):
        write(key, [[d] + [num(f.loc[d, m]) for m in MEASURES] for d in ORDER])
    write("excess_measures", [[d] + [num(exc.loc[d, m], 2) for m in MEASURES if m != "phi"] for d in ORDER])
    write("level_spi", [[d] + [num(piv(c).loc[d, m]) for m in ("spf", "spi", "spi_g") for c in ("native", "br")]
                        + [num(with_spf.loc[d, "spi"])] + [num(piv(c).loc[d, "spi"]) for c in ("excess", "equal_hp")] for d in ORDER])

    s = pd.read_csv(OUT / "synthetic.csv")
    s = s[(s.model == "native") & s.scenario.isin(["D1", "D2", "D3", "D4", "D5"])].groupby("scenario")
    cols = ("spf", "spi", "cont", "gwo", "jac", "wjac", "cos", "mdi", "phi", "ko")
    med = s[list(cols)].median()
    write("synthetic", [[d] + [num(med.loc[d, c]) for c in cols] for d in med.index])

    nulls, fixed = pd.read_csv(OUT / "refit_nulls.csv", index_col=0), pd.read_csv(OUT / "fixed_null.csv", header=[0, 1], index_col=0)
    write("refit_nulls", [[d] + [num(nulls.loc[d, f"{k}_{v}"]) for v in ("obs", "joint", "independent") for k in ("native_hp", "br")]
                          + [num(nulls.loc[d, c]) for c in ("observed", "excess_joint", "excess_independent")] for d in ORDER])
    write("fixed_null", [[d] + [num(fixed.loc[d, (c, k)]) for k in ("native", "native_hp", "br") for c in ("null", "delta", "above")] for d in ORDER])

    h = pd.read_csv(OUT / "heldout.csv", index_col=[0, 1])
    he, hl = pd.read_csv(OUT / "heldout_excess.csv", index_col=0), pd.read_csv(OUT / "heldout_lift.csv", index_col=0)
    write("heldout", [[d, num(h.loc[("native", d), "rho"], 3), num(h.loc[("br", d), "rho"], 3), num(h.loc[("native", d), "abs"], 3), num(h.loc[("native", d), "abs_val_test"], 3),
                       num(h.loc[("native", d), "top5"], 1), num(he.loc[d, "inbag"], 3), num(he.loc[d, "test"], 3), num(hl.loc[d, "predicted"]), num(hl.loc[d, "observed"])] for d in ORDER])
    write("probabilities", [[d] + [num(proba.loc[d, c], 3) for c in ("brier_native", "brier_br", "ll_native", "ll_br", "diff", "diff_rand", "prev", "prev_rand")] for d in ORDER])
    size = pd.read_csv(OUT / "size.csv", index_col=[0, 1])
    write("size", [[d] + [f"{int(size.loc[(d, k), 'nodes']):,}" for k in ("native", "native_hp", "br")] + [f"{size.loc[(d, k), 'trace_length']:.1f}" for k in ("native", "native_hp", "br")]
                   + [f"{size.loc[(d, k), 'active']:.0f}" for k in ("native", "native_hp", "br")] for d in ORDER])
    for f in sorted(TABLES.glob("*.tex")):
        print(f"--- {f.name}\n{f.read_text()}")


if __name__ == "__main__":
    main()
