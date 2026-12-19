# Market-execution empirical study: professor review package

Alhamza Abu-ragheef — packaged 20 October 2026

This package contains the four executed notebooks corresponding to the empirical study discussed in the thesis, the actual historical calibration inputs, the shared simulator and learning code, the frozen model kernels, and the saved replication-level and summary results. The experiment outputs are preserved from the original run; packaging is not a new 400-repetition experiment.

## Start with these notebooks

| Part | Notebook | Main questions |
|---|---|---|
| I | `Part_I_Oracle_Behavior_Policy.ipynb` | One-step allocation; sequential DP versus myopic allocation; slippage sensitivity; pilot learning and its cost. |
| II | `Part_II_Uniform_DR_Risk.ipynb` | Conditional unbiasedness; oracle variance plus prediction-error penalty; pilot/final sample sizes; population-MSE minimizers. |
| III | `Part_III_Learned_MSE_Criterion.ipynb` | Reference identity; estimated criterion; policy selection; conditional and pilot-averaged benchmarks; final MSE and full-budget comparisons. |
| IV | `Part_IV_Continuous_Class_Hanna.ipynb` | Same continuous policy class for both methods; frozen-Hanna checkpoint comparison; native-Hanna final MSE; separately labeled older six-step results. |

The four standalone downloads previously supplied in the chat contain the same source/results bundle inside each notebook. These package editions use the adjacent `market_execution_runtime` directory instead, so the code is readable and the large bundle is not repeated four times. Their numerical implementation and experiment results are the same. `NOTEBOOK_PROVENANCE.json` identifies the original standalone notebooks and common bundle by SHA-256.

## What data are included?

- `market_execution_runtime/raw/AAPL`, `raw/AMZN`, and `raw/MSFT`: the six original LOBSTER message/order-book CSVs, plus the original LOBSTER field-description README in each stock folder. No purchase or download is needed to inspect or recalibrate these inputs.
- These are five-level public samples for **21 June 2012 only**. Five book levels are supplied; the finite model uses the best bid and best ask. The first 70% of clock time calibrates the model and the final 30% supports intraday holdout diagnostics.
- `DATA_PROVENANCE.json`: exact filenames, stock/date, row counts, columns, file sizes, original archive URLs, and SHA-256 checksums. All six CSV hashes match the calibration used by the experiments.
- `market_execution_runtime/calibration.json` and `calibration_verified.json`: fitted market parameters and the independently reproduced calibration.
- `market_execution_runtime/checkpoints`: the exact baseline frozen kernel shared by all four parts, the two alternative construction seeds, and the lower-price-movement kernel used in sensitivity analysis.
- `market_execution_runtime/results`: all 38 saved CSVs, including individual repetition results, candidate risks, numerical checks, and summaries. `legacy_results` separately preserves the earlier experiment's archived outputs.

The historical CSVs are used to calibrate market features. Pilot, reference/design and final execution trajectories are **simulated**. Individual simulated trajectory arrays were not retained as permanent files; the code and seeds reproduce them. The saved raw-result CSVs contain repetition-level statistics, not every action/reward from every simulated trajectory. This is the complete retained computational record, not a claim to possess actual executions of the hypothetical trading policy.

No multi-day SPY dataset was used in the results discussed here. The original four supplied notebooks and `Mass1.pdf` are retained under `original_inputs` to make the lineage inspectable. They are historical inputs, not the four main 96-step notebooks listed above.

## Run the notebooks or inspect the saved results

1. Extract the entire ZIP; keep the notebooks next to `market_execution_runtime`.
2. Use Python 3.12 and install dependencies: `python -m pip install -r requirements.txt`.
3. Run `python scripts/verify_package.py` to check the file inventory and hashes.
4. Open the notebooks with JupyterLab (`python -m jupyterlab`). The saved outputs are already visible.
5. Keep `RECOMPUTE = False` to check the frozen models and display the saved tables/figures. This is an inspection run, not a rerun of the simulations. `python scripts/run_saved_notebooks.py` executes that same mode without a Jupyter server.

The original pinned scientific-package versions are recorded in `market_execution_runtime/requirements.txt` and `manifest.json`. Numba resolves its llvmlite dependency during normal installation. Internet access is needed only to install missing Python packages, not to access the supplied historical data or saved results.

## Reproduce the calculations

- **Historical calibration, without downloading:** `python scripts/check_calibration.py`. This recomputes the fitted parameters from the included CSVs and checks them against the original calibration without overwriting the recorded parameters.
- **Numerical identities and gradients:** `python scripts/check_models.py`. This loads all four kernel sets, verifies the baseline model hashes, and reruns the independent numerical checks. It writes fresh check outputs under `review_validation`, not over the original experiment results.
- **One part:** `python market_execution_runtime/run_part.py 1` (replace `1` with `2`, `3`, or `4`). Then run `python market_execution_runtime/summarize.py` and `python market_execution_runtime/figures.py`.
- **All parts and auxiliary sensitivities:** `python market_execution_runtime/run_all.py`.
- Alternatively set `RECOMPUTE = True` in the corresponding notebook and run it. Part III's full-budget comparator table uses the joint comparison runs generated in Part IV; rerun Part IV too if a fully fresh set of all comparative results is required.

Simulation reruns overwrite their result CSVs. Use a working copy if you want to preserve the archived results and their checksums. All parts intentionally reuse the frozen baseline law; rebuilding that law is a different task from drawing new trajectories. To rebuild a kernel, call `engine.load_models(rebuild=True, ...)` with its recorded settings. The exact frozen files are supplied because the numerical results are conditional on those laws.

## Common protocol and interpretation

- 96 scheduled decisions over 180 seconds, with 1.875-second intervals and four initial inventory lots. Orders can finish earlier; the remaining scheduled steps are absorbing zero-reward tails. The one-step test is explicitly the terminal-decision subproblem.
- One chosen-parameter specified environment and three LOBSTER-calibrated finite queue-reactive environments. All four parts share the baseline environment and fixed target for each model.
- 400 primary repetitions per condition; 800 independent pilot repetitions for population-risk benchmarks. The extra 800 are evaluator calculations, not learner training data.
- `C` is a one-trajectory fitted-DR variance, equal to `n × conditional MSE` for a frozen behavior policy and fresh final data. The oracle EIF variance uses true value functions. The learned criterion targets `S = C + V(pi)^2`.
- Integrated MSE averages the conditional MSE computed from simulator probabilities. Raw MSE averages squared errors from the final samples actually generated. Rare outcomes can make these empirical summaries very different.
- Hanna native retains all post-pilot DR contributions and continues adapting; frozen Hanna learns for 640 trajectories and then uses only fresh final data. Each native contribution uses the behavior probabilities that generated its trajectory.
- The **4.18%, 7.93%, and 1.89%** gains belong to the archived **six-decision/30-second** experiment, not the main 96-decision experiment. Table 8.25's 96-step gains are 1.108% (specified), 11.277% (AMZN), and large negative mean gains for AAPL/MSFT.
- The calibrated study uses one historical day and hypothetical execution outcomes. It does not establish a strong practical-finance advantage or validated real-market execution performance.

## Finding a thesis table or figure

`TABLE_AND_FIGURE_MAP.csv` links chapter numbering to notebooks, result CSVs, and figures. In particular, Table 8.24 reports MSE multiplied by 1,000; Table 8.26 reports unscaled MSE. Table 8.28 is sample-count arithmetic, not another simulation. Part III and Part IV sometimes use separate repetitions; their averages should not be substituted for each other merely because sample sizes match.

`chapter_snapshot` contains the original 20-page empirical chapter and its editable Word version. These are archived snapshots, not a consolidation of every subsequent wording edit in chat. `original_generation` preserves the original document/notebook assembly scripts and original README for provenance; these scripts assume the original working layout and are not the recommended rerun entry points. The old README's statement that raw archives are not redistributed does not describe this new package, which supplies the extracted raw CSVs.

`review_validation` records the checks actually performed when preparing this package. No new full simulation run should be inferred from those checks. `FILE_MANIFEST.json` and `SHA256SUMS.txt` provide the package inventory and checksums.
