# Mapping to THESIS_DECISIONS_v3.0

| Research decision | Starter-kit implementation |
|---|---|
| AME2016 only classifies `(A,Z)` availability | `prepare_ame_sets.py` reads AME2016 keys only |
| AME2020 is the only reference-energy source | `D_shared` and `D_new` retain `B_AME2020_MeV` |
| `D_shared = D2016_valid ∩ D2020_valid` | `prepare_ame_sets.py` inner join on A,Z |
| `D_new = D2020_valid \ D2016_valid` | `prepare_ame_sets.py` left anti-join on A,Z |
| Fixed Chowdhury et al. 2005 SEMF; no refit | `build_residual_split.py` |
| Residual computed on all D_shared before 80:20 split | `build_residual_split.py` |
| Stratify by mass range and Z,N parity; record seed | `inspect_shared_distribution.py`, `build_residual_split.py` |
| AI Feynman uses training only | `run_aifeynman_train_only.py` calls `run_AI_all()` on training file only |
| Validation selects equation; no D_new leakage | `score_validation.py` |

This starter kit does not lock the actual mass-bin boundaries, random seed, final AI-Feynman runtime, NN epochs, or final correction equation. These must be recorded based on the actual experiment.
