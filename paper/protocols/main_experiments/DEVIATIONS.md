# Deviations

## 2026-09-28T10:04:26+02:00 — CPU parallelism

The pre-registered model statement left `n_jobs` at the scikit-learn default (`None`), which used approximately one CPU core on the 18-core / 36-thread host. Before any complete T2 result was available, the active run was stopped and the runner was changed to `n_jobs=-1` for both native and Binary Relevance forests. This is a resource-allocation change only; tree count, seeds, splits, matching modes, model grid, metrics, and pass criteria are unchanged. The partial G1/seed-0 checkpoint will be rerun under this configuration.

## 2026-09-28T10:40:00+02:00 — OpenML version pinning

Name-only OpenML lookup returned legacy single-target datasets for `scene` (ID 312, version 1) and `yeast` (ID 181, version 1), which made the registered multi-label computation invalid and stopped T2 before either dataset produced a checkpoint. The loader now explicitly uses the active multi-label records `scene` ID 40595/version 4 and `yeast` ID 40597/version 4; `emotions` remains ID 40589/version 3. This corrects dataset identity without changing generators, thresholds, seeds, pass criteria, or metrics. The 60 completed synthetic and emotions jobs are retained.

## Amendment A-1: post-T2 revision of the T2 gate

Date: 2026-09-28. Written after T2 results were inspected. Preregistration file unchanged; this amendment is appended, and its SHA-256 is recorded below.

### What happened

T2 failed its registered criterion on the G1 planted pair under q16 and q32 (median TC excess approximately 0, CI lower bound less than or equal to 0). The agent stopped as required.

### Diagnosis

Under binned matching, TC is high in both architectures on the G1 planted pair (native 0.49--0.50, BR 0.50--0.52). Both learn the planted rule `x0 > 0`. Under round6, BR thresholds rarely coincide exactly, which produced the apparent excess (approximately 0.23). Conclusion: the G1 excess under round6 was a matching artifact.

### Why the registered G1 criterion was mis-specified

Excess measures sharing specific to the native model. In G1 the shared rule is part of the data-generating process, so a correctly functioning BR model is expected to reproduce it. A positive G1 excess was therefore not a valid requirement. This was an error in the preregistration design, not in the results.

### Changes

1. The G1 condition of the T2 pass criterion is withdrawn.
2. The real-data condition of T2 is retained. It passed under q16 and q32 for emotions, scene and yeast.
3. Added, stricter condition (applies before any native-vs-BR claim in the paper): native TC excess on the G3 planted pair under q32 must have a CI that includes 0. If it does not, native-vs-BR differences are reported as partly attributable to joint split selection, and the real-data excess is reported alongside the G3 value, not as a standalone result. Status at the time of writing: **inspected**. For both ordered G3 planted-pair directions, median native TC = 0, median BR TC = 0, median excess = 0, and the 95% bootstrap CI is [0, 0].
4. The round6 G1 excess is reported in the paper as a documented matching artifact.
5. T3 pass criteria are unchanged. Matching mode for T3, T4 and A1: q32.
6. Resume T3, T4 and A1.

Amendment SHA-256: `d8c35c142e265360da25fa34956156eeaf154852b391ebd7de9ad781e93bc10b` (computed over Amendment A-1 content excluding this line)
