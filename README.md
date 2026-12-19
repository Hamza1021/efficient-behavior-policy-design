# Learning Efficient Behavior Policies for Dynamic Policy Evaluation

**Doubly Robust Estimation and Uniform Convergence Guarantees**

Master's thesis research code — Alhamza Abu-ragheef, Technical University of Munich (TUM), Chair of Applied Econometrics, 2026. Supervisor: Prof. Helmut Farbmacher. Thesis grade: 1.0 (German grading scale).

This repository accompanies the empirical study of information-efficient behavior-policy design for off-policy evaluation (OPE). It investigates how to allocate trajectories to estimate the value of a fixed target policy, and whether the reduction in estimation variance is large enough to justify the cost of learning a behavior policy. The experiments combine semiparametric efficiency theory, sequential doubly robust (DR) estimation, dynamic programming and empirical risk minimization in a financial market execution simulator.

## Research design

The main study uses a **96-decision, 180-second execution horizon**, an inventory of four lots and three actions (passive buy-one, aggressive buy-one, aggressive buy-two). It compares a fully specified reference environment with finite queue-reactive models calibrated to LOBSTER samples for AAPL, AMZN and MSFT on 21 June 2012. Every execution trajectory is simulated; the historical market observations are used for calibration, not as realized executions of the hypothetical trader.

| Part | Research question | Notebook |
| --- | --- | --- |
| I | Oracle efficient-influence-function (EIF) allocation, myopic versus dynamic allocation, and feasible pilot learning | [Oracle behavior policy](notebooks/Part_I_Oracle_Behavior_Policy.ipynb) |
| II | True fitted-DR risk, nuisance-estimation penalties and uniform risk convergence over a finite policy class | [Uniform DR risk](notebooks/Part_II_Uniform_DR_Risk.ipynb) |
| III | Learning the MSE criterion using reference trajectories, empirical risk minimization and final estimator performance | [Learned MSE criterion](notebooks/Part_III_Learned_MSE_Criterion.ipynb) |
| IV | Continuous-class optimization and budget-matched comparison with native Hanna DR-BPG | [Continuous class and Hanna comparison](notebooks/Part_IV_Continuous_Class_Hanna.ipynb) |

The original design uses 400 primary repetitions per condition, 800 independent pilots for population-risk benchmarks, a 25-point parameter grid and a continuous two-dimensional policy class. The main behavior-policy class mixes each learned policy with 25% of the target policy. The frozen market kernels use 4,096 draws per state-action pair. See the [original experiment manifest](market_execution_runtime/manifest.json) for exact settings and seeds.

## Selected findings from the archived experiments

| Environment | Oracle DP: EIF variance reduction vs. on-policy | Oracle DP: reduction vs. myopic | Pilot-learned policy: MSE reduction vs. on-policy sample mean at total N=6,000, m=320 |
| --- | ---: | ---: | ---: |
| Specified | 13.92% | 0.27% | 9.93% |
| AAPL | 23.86% | 0.27% | 18.76% |
| AMZN | 23.62% | 0.44% | 16.87% |
| MSFT | 20.85% | 0.97% | 10.74% |

Sources: [oracle comparison](market_execution_runtime/results/oracle_comparison.csv) and [pilot budget gains](market_execution_runtime/results/part1_budget_gains.csv). These are archived simulator-based results, not independently replicated trading performance. Oracle and feasible pilot-based results address different estimands and budgets.

![Archived pilot-budget experiment](market_execution_runtime/figures/pilot_budget.png)

The results also document limitations: estimating a criterion over the broad calibrated policy class can select extremely high-risk policies. In the archived continuous-class comparison, native Hanna DR-BPG attains lower integrated MSE at the tested matched total budgets in all four environments. These outcomes, including rare-tail failures and sensitivity results, are retained rather than omitted. See [Part IV comparisons](market_execution_runtime/results/part4_comparison.csv) and the notebooks for interpretation.

## Repository structure

```text
.
├── notebooks/                     # Four original analyses, with shared setup
├── market_execution_runtime/
│   ├── legacy_core.py             # Environment, transitions, reward model, DR and policy methods
│   ├── engine.py                  # 96-step experiment engine, allocation and learning routines
│   ├── experiments.py             # Four main simulation studies
│   ├── calibrate.py               # Historical LOBSTER calibration
│   ├── recalibrate.py             # Download and calibration checks (optional)
│   ├── validation.py              # Numerical identities and independent checks
│   ├── market_checks.py           # Holdout and kernel sensitivity diagnostics
│   ├── floor_sensitivity.py       # Overlap-floor sensitivity study
│   ├── summarize.py / figures.py # Summary tables and plots
│   ├── calibration*.json         # Original fitted and checked parameters
│   ├── checkpoints/              # Four exact kernels, losslessly compressed
│   ├── results/                  # All 38 archived main-study CSV files
│   ├── figures/                  # Four original plots
│   ├── legacy_results/           # All 13 retained files for the six-step comparison
│   └── raw/                      # Instructions only; raw data not redistributed
├── docs/                         # Data dictionary, provenance, table map, original inventories
├── scripts/                      # Verification, setup and isolated reruns
├── tests/                        # Integrity and reduced numerical smoke tests
└── requirements.txt              # Original environment dependencies
```

For function-level navigation, see the [code guide](docs/CODE_GUIDE.md).

## Reproduction

Use Python 3.12, corresponding to the original study environment. Run commands from the repository root. Start a virtual environment and install the recorded dependencies:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

### 1. Verify and inspect the archived study

```bash
python scripts/check_repository.py
python scripts/check_repository.py --models
python scripts/check_inventory.py
python scripts/check_notebooks.py
jupyter lab
```

The first command verifies all 59 original embedded artifacts against SHA-256 checksums without requiring numerical packages. The second restores the baseline checkpoint from its compressed archive, loads the four original models and checks the original model hashes. Open a notebook and run its cells with `RECOMPUTE = False` (the default) to display the original saved results without rerunning the expensive simulations. The repository contains executed outputs, result CSVs and plots, so they can also be inspected directly on GitHub.

The checkpoint is a Python pickle from the original author-provided notebooks. As with all pickles, only deserialize it if you trust its origin; the supplied checksum detects accidental changes but does not independently establish trust.

### 2. Run a fresh simulation in an isolated directory

```bash
python scripts/run_study.py 1 --output runs/part1
python scripts/run_study.py all --output runs/full
```

By default, the runner uses the original primary and population-pilot repetition counts. Choose a new output directory for each run. A reduced-repetition experiment can be requested with `--reps 2 --reference-reps 2`, but its results are only suitable for debugging. Setting `RECOMPUTE = True` in a notebook also invokes an isolated rerun of its corresponding part. For a single-part rerun, cross-part summary tables use archived inputs for the other parts; the runner records this explicitly in `rerun_metadata.json`. Supplementary diagnostic tables are copied, not recalculated, by the primary runner. The isolated runner verifies and unpacks all four kernels in the new directory. The original run_all.py and run_part.py write in place. Use scripts/run_study.py to protect the archive. Full reruns are computationally expensive.

For a focused smoke test:

```bash
python -m unittest discover -s tests -v
```

## Data availability and limitations

The retained-data inventory has 89 entries. This repository provides 80, including all 38 main-study CSVs, all four plots, four compressed kernels, all 13 legacy files and both historical runners. The October review package supplied the items missing from the notebook bundle. The baseline uses the archived calibration and needs no raw files.

The other nine entries are six LOBSTER CSVs and three provider README copies. They were verified privately and excluded from distribution. If you have the original review ZIP and permission to use the data, keep it outside this repository and run the following in a private checkout.

```bash
python scripts/check_inventory.py --review /path/to/Market_Execution_Complete_Review_Package.zip
python scripts/check_calibration.py
```

The first command restores and checks the raw files. The second compares 12 calibration fields per asset and writes to review_validation/. See [data provenance](docs/DATA_PROVENANCE.json) for the sample sources. Keep private data outside public uploads. To unpack all four kernels for independent analysis, use `python scripts/check_inventory.py --unpack`.

Historical scope is a single trading date; Monte Carlo uncertainty is conditional on the frozen simulator, not across independent historical days. Actual fills, market impact and execution performance were not validated using realized trades by the hypothetical policy. The earlier six-decision, 30-second experiment is distinct from the main 96-decision study. See [reproducibility notes](docs/REPRODUCIBILITY.md) and [table and figure map](docs/TABLE_AND_FIGURE_MAP.csv).

## References

- Hanna et al. (2024), [Behavior Policy Search for Policy Evaluation](https://www.jmlr.org/papers/v25/21-0346.html).
- Jiang and Li (2016), [Doubly Robust Off-policy Value Evaluation for Reinforcement Learning](https://proceedings.mlr.press/v48/jiang16.html).
- [LOBSTER public data samples](https://data.lobsterdata.com/info/DataSamples.php).

No open-source license has been assigned by this packaging step; the author should select one only after confirming publication and third-party rights.
