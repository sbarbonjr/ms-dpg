# Paper reproducibility

This folder is separate from the library in `src/msdpg`. It holds the protocols, the scripts and the stored results behind the tables and figures of the paper.

```bash
conda env create -f environment.yml
conda activate msdpg-paper
make check      # library tests and protocol checksums
make tables     # LaTeX rows in generated/tables/, from the stored results
make figures    # PDF figures in generated/figures/, from the stored results
make graphs     # contracted views; fits two forests and needs Graphviz
```

## Contents

| Folder | Content |
|---|---|
| `protocols/` | One protocol per group of analyses, with checksums and deviations |
| `experiments/` | Scripts that fit the models and write the results |
| `dpg_mtl/` | The implementation used by the scripts. `tests/test_parity.py` checks the `msdpg` library against its stored output |
| `results/` | Stored results |
| `scripts/` | Checksum verification and two lightweight plots |

## Scripts

Run from this folder, for example `PYTHONPATH=.:../src python -m experiments.extended_benchmarks.run`.

| Analysis | Script | Results |
|---|---|---|
| Predicate matching | `t2_matching` | `t2_*.csv` |
| Scenarios D1–D5, mass-based containment | `t3_discrimination` | `t3_*.csv` |
| Native against BR: *emotions*, *scene*, *yeast* | `t4_real_case` | `t4_*.csv` |
| Native against BR: six further benchmarks, label sets, nulls | `extended_benchmarks.run`, then `.analyze` | `extended_benchmarks/` |
| *yeast* with 14 labels | `sens_yeast14` | `sens_yeast14/` |
| Nulls at default hyperparameters | `permutation_controls` | `permutation_controls_*.csv` |
| Activity cut-offs on D1–D5 | `a1_cutoffs` | `a1_cutoffs.csv` |
| 36 extraction settings, parity | `robustness.run`, `.analyze`, `.parity` | `robustness/` |
| TreeSHAP rankings | `postreg_hp_control`, `extended_benchmarks.run_shap` | `postreg_explanation/`, `extended_benchmarks/shap/` |
| Measures, neutralization, nulls at equal hyperparameters, unseen inputs, probabilities, size | `additional_analyses.run`, then `.analyze` | `additional_analyses/` |
| Scenarios D6 and D7 | `additional_analyses.synthetic` | `additional_analyses/synthetic.csv` |
| Active sets under the fixed-tree null (exploratory) | `additional_analyses.explore_null` | `additional_analyses/explore_fixed_null.csv` |
| Global and local lifts | `lift_local` | Written when run |
| Intensity variants on D1–D5 | `spf_graded` | `spf_graded_*.csv` |
| Case studies and atlas | `contracted_view.run`, `atlas.run`, `flags_illustration`, `flags_benchmark` | `contracted_view/`, `atlas/`, `flags_benchmark/` |
| Numerical checks of the propositions, depth approximation | `check_theory_properties`, `check_depth_heuristic` | Printed |
| Running time | `benchmark_complexity` | `complexity/` |

Earlier scripts call SPF `TC` or `tc`, and scenarios D1–D5 `G1`–`G5`.

## What is not stored

The per-job files of `robustness.run` (12 MB) and `additional_analyses.run` (30 MB) and the predicate-level lifts (10 MB) are left out. The corresponding `analyze` scripts need them, so run the first step before those. The tables and figures above only need the stored summaries.

Figures use DejaVu Serif unless Latin Modern is converted with `experiments/fonts/make_ttf.py`.

The six further benchmarks take about three hours on 36 CPU cores. Data are downloaded from OpenML.
