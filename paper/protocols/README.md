# Protocols

Each folder holds the protocol of one group of analyses. `PROTOCOL.sha256` is the checksum recorded before that analysis was run.

| Folder | Analyses | Published text |
|---|---|---|
| `main_experiments` | Predicate matching, scenarios D1–D5 (`G1`–`G5` in the code), native against BR on three benchmarks, activity cut-offs | One administrative field removed. `DEVIATIONS.md` records the changes made during the study, including a criterion withdrawn after its result had been seen |
| `extended_benchmarks` | Six further benchmarks, label sets, label nulls, TreeSHAP rankings | `PROTOCOL.original.md` is the text of the recorded checksum; `PROTOCOL.md` adds the deviations |
| `robustness` | 36 extraction settings, parity, contracted views | Unchanged |
| `contracted_view` | Coverage and stability of the contracted views | Unchanged |
| `atlas` | One explanation per benchmark | One output path shortened |
| `additional_analyses` | Alternative measures, neutralization, nulls at equal hyperparameters, fixed-tree null, unseen inputs, probabilities, model size | Title and output path shortened, and deviations added |

Where the published text differs from the recorded one, the recorded checksum cannot be recomputed from this repository. `PUBLISHED.sha256` then identifies the published text, and `make check-protocols` says which of the two was verified.
