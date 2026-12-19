# All retained data for the four-part empirical study

This archive contains the historical inputs, fitted parameters, exact frozen simulation models, and all retained experimental result files from the four-part 96-decision study. The older six-decision comparison is retained separately. Data and source code are copied unchanged from the review package; this export does not rerun the experiments.

| Location | Contents |
|---|---|
| market_execution_runtime/raw/ | Six original LOBSTER message/order-book CSVs and original field descriptions for AAPL, AMZN, MSFT on 21 June 2012. |
| market_execution_runtime/calibration.json | The market parameters used in the experiments. |
| market_execution_runtime/calibration_verified.json | Independently reproduced calibration parameters. |
| market_execution_runtime/checkpoints/ | Four exact frozen model-kernel files: baseline, two alternative construction seeds, and lower-price-movement sensitivity. |
| market_execution_runtime/results/ | All 38 main-study CSVs, including repetition-level statistics, risks, selections, diagnostics and summary tables. |
| market_execution_runtime/legacy_results/ | Thirteen archived files for the earlier comparison, including replication results and calibration metadata. |
| market_execution_runtime/figures/ | Four plots derived from saved results. |
| market_execution_runtime/manifest.json | Experiment settings, seeds, dependencies, and original result hashes. |
| market_execution_runtime/*.py | Calibration, simulation, learning, evaluation and summary code. |
| TABLE_AND_FIGURE_MAP.csv | Map from thesis table/figure numbers to result files; notebook names refer to the separately provided four notebooks. |
| DATA_DICTIONARY.md | Raw and derived data definitions. |
| DATA_PROVENANCE.json | Historical dates, row counts, source URLs and raw-data hashes. |
| DATA_INVENTORY.csv / SHA256SUMS.txt | Complete inventory and checksums for this export. |

Historical coverage is one trading day, 21 June 2012. The first 70% of observed clock time was used for calibration, with the final 30% for intraday holdout diagnostics. No multi-day SPY dataset was used for these results.

Pilot, design/reference and final execution trajectories were simulated. Individual trajectory arrays were not retained as files. The saved result CSVs contain repetition-level statistics, not every simulated action and reward. The generators and recorded seeds are included to regenerate trajectories. The specified environment uses chosen parameters in the source code and saved model files.

To regenerate a part in a working copy, install the dependencies and run python market_execution_runtime/run_part.py 1 (or 2, 3, 4). See the complete review package for the executed notebooks and detailed reproduction guide. Rerunning simulations overwrites result files, so preserve this archive when comparing against the original outputs.
