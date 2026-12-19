# Code guide

The ten original Python source files were recovered from the identical embedded bundle in each of the four supplied notebooks. They have not been refactored internally, so their hashes still agree with the original experiment manifest. The following map identifies the environment and algorithms without changing imports or numerical logic.

| Component | Original implementation |
| --- | --- |
| Environment / MDP | [`legacy_core.py`](../market_execution_runtime/legacy_core.py): `Model`, `specified_model`, `calibrated_model`, `qr_banks` |
| Target and behavior policy family | `Model.target`, `Model.candidates`, `policy_and_score` in `legacy_core.py` |
| Monte Carlo trajectories | [`engine.py`](../market_execution_runtime/engine.py): `sample_fast`, `sample`, `load_models` |
| Oracle EIF optimization | `Model.eif_variance`, `Model.oracle`, `floor_allocate`, `dp_allocation` |
| Fitted nuisance values and DR estimation | `fast_fit`, `fit_values` in `engine.py`; `dr_values`, `fast_conditional_mse` in `legacy_core.py` |
| Conditional risk and decomposition | `risks_many`, `risks`, `penalty_many`, `mean_dr` in `engine.py`; `Model.moments` in `legacy_core.py` |
| Reference-data criterion | `f_fast`, `contributions`, `FastObjective` in `engine.py`; `DesignObjective`, `select_continuous` in `legacy_core.py` |
| Hanna baseline | `hanna_gradient`, `native` in `engine.py` |
| Four primary experiments | [`experiments.py`](../market_execution_runtime/experiments.py): `part1`, `part2`, `part3`, `part4` |
| Independent validation | [`validation.py`](../market_execution_runtime/validation.py): `forward_second`, `validate`; `legacy_core.numerical_checks` |
| Data calibration | [`calibrate.py`](../market_execution_runtime/calibrate.py): `calibrate_pair`, `calibrate_all`, `obtain_public_samples` |

The repository-level scripts perform artifact verification, prepare the archived baseline checkpoint and execute the original study in a separate directory. These wrappers are additions, not part of the original scientific implementation.
