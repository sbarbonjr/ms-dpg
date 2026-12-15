# Additional analyses: protocol

Written before any of the quantities below was computed. The stored results of the
earlier experiments (SPF, nulls, robustness, graded variant on three benchmarks) were
known. Existing scripts and result files are not modified. Outputs go to
`results/additional_analyses/`. Datasets, label subsets (top8), partitions, repetitions (0-9),
predicate matching (q32), activity rule (top 25%, minimum 5%) and stored BR
hyperparameters are those of the earlier experiments; nothing is re-tuned.

Models refitted per benchmark and repetition: `native` (defaults), `br` (stored
hyperparameters), `native_hp` (native at the BR hyperparameters), `native2` (native with
another randomization). `br_sub` keeps the first 200 // L trees of each BR forest, so that
the total number of trees matches the native forest.
Check: test macro-F1 of `native` and `br`, and the median SPF excess, must equal the stored values.

## Q1. Does SPF add to simpler predicate-level overlap measures?

All measures use the same predicate keys; those based on active sets use the same sets.
For an ordered pair (A,B), with active sets A_A, A_B, C = A_A & A_B and gains g:
- `jac`  |C| / |A_A | A_B|                         (symmetric)
- `wjac` sum min(gA',gB') / sum max(gA',gB'), g' = gains normalized to sum 1, all positive-gain predicates (symmetric)
- `cos`  cosine of the two gain vectors, all predicates (symmetric)
- `cont` |C| / |A_B|                               (directional)
- `gwo`  sum_{C} gB / sum_{A_B} gB                 (directional)
- `tcov` fraction of traces with positive B mass that contain a predicate of C (directional; SPF without mass)
- `mdi` (cosine of per-feature gains) and `phi` as feature- and label-level references.

Q1a. Known answers. Scenarios D1-D5 (stored generators) and two sweeps (10 repetitions each):
- D6, mass share: s~Bern(q), u~Bern((.5-q)/(1-q)), y0=s, y1 = s or u, so P(y1)=.5 and a fraction
  2q of the positives of y1 satisfies the shared condition; 2q in {.1,.2,.4,.6,.8,.9}.
  Target for SPF(0->1): 2q. Reported: value against target, mean absolute error, Spearman.
- D7, degree: y0 = [x0>0][x9>0]; y1 = [x0>0] and k private conditions [x_i>t_k], i=1..k, with t_k such that
  P(y1)=.25; k in {1,2,3,4}. Every positive of y1 satisfies the shared condition, whose share
  of the planted conditions is 1/(k+1). A coverage measure should not follow 1/(k+1); an intensity measure should.
In both, features are 50, n = 1500, labels 2 and 3 and the 5% label noise are as in D1-D5.

Q1b. External criterion, defined on the model output and by none of the measures. Knock-out: the splits that
produce a predicate of a set S are neutralized (both branches followed, weighted by the in-bag fractions), and
D_B(S) is the mean absolute change of the predicted probability of B over the test instances.
- Primary: KO(A->B) = D_B(A_A) / D_B(A_B), how much B depends on the conditions active for A.
- Secondary: KO_C(A->B) = D_B(C) / D_B(A_B).
For each benchmark, repetition and model (native, native_hp, br), the Spearman correlation over ordered pairs
between each measure and KO. Summary: median over repetitions per benchmark, then over the nine benchmarks;
SPF is compared with each alternative by the nine benchmark-level paired differences (exact Wilcoxon, two-sided).
If an alternative tracks KO as well as or better than SPF, this is reported and the claims are adjusted.

Q1c. On the benchmarks: Spearman of each measure with SPF over pairs; stability, as the mean Spearman of the pair
rankings between repetitions; native minus BR excess of each measure.

## Q2. Coverage and intensity

The stored variant `spf_act` (fraction of the distinct B-active predicates of a trace that are shared, weighted by
B mass) is named intensity (SPI) and extended from three to nine benchmarks; `spi_g` weights the predicates by gB.
Reported: medians, rank correlation with SPF, native-BR excess, D7.

## Q3. What part of the sharing is architectural?

- Refit nulls for `native_hp` and `br`, i.e. at equal hyperparameters: training labels permuted jointly by row, and
  independently by column (one permutation per repetition, same generators as before). Quantity: native_hp - br
  excess with observed and with permuted labels. A positive excess without signal is the part that the
  architecture produces by itself.
- Fixed-structure null for `native`, `native_hp` and `br`: the fitted splits, traces and leaf weights are kept, and
  the rows of Y are permuted jointly among the training instances; class fractions, gains, active sets, masses and
  SPF are recomputed (20 permutations, no refit). Reported per model: mean null SPF, dSPF = observed - null mean, the fraction of
  pairs above all 20 null values, and z when the null sd exceeds 1e-6. These are contrasts against the stated null,
  not estimates of shared predictive information.

## Q4. Held-out distribution

Trees, leaf probabilities, gains and active sets stay fixed; only leaf weights change: w_r becomes the number of
test instances reaching r, so the mass is n_test(r) p_rl. Test labels are not used for SPF.
Reported per model: Spearman and median absolute difference between in-bag and test SPF over pairs; overlap of the
five highest pairs; agreement of the sign of SPF(A->B)-SPF(B->A) among pairs whose in-bag difference exceeds .02;
native-BR excess on test masses. Reference for sampling: the same quantities between validation and test masses.
Lifts (native): mass-weighted agreement of the class of each shared active predicate (both lifts above 1, one above
and one below, both below), in-bag against test, with the model probabilities and, separately, with the observed test labels.

## Q5. Parity in probability

Macro Brier score, macro log loss (probabilities clipped to [.005,.995]), mean absolute difference of the predicted probabilities
(native against br, and native against native2 as reference), and mean absolute difference of the predicted prevalence. The
macro-F1 criterion (.015) is unchanged.

## Q6. Size

Nodes, leaves, depth, trace length, distinct predicates, active and shared sets; excess of `native_hp` over `br` (equal trees
per label) and over `br_sub` (equal total trees).

## Inference

The benchmark is the unit of generalization: the nine benchmark-level median excesses are tested with an exact one-sided
Wilcoxon signed-rank test, and again on the six benchmarks at parity. Within a benchmark, repetitions reuse the same instances;
intervals for the mean over repetitions use the corrected resampled t (variance factor 1/10 + n_test/n_train). The stored
per-benchmark Wilcoxon tests are kept as descriptions of consistency over partitions. Label pairs are never treated as
independent observations. All benchmarks and all measures are reported, whatever the outcome.

## Deviations

None in the specified analyses. One exploratory analysis was added after the results were seen
(`explore_null.py`, three repetitions): the size of the active sets under the fixed-structure null.
It is described as exploratory in the manuscript.
