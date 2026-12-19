# Reproducibility and packaging record

## Preserved evidence

The four source notebooks contained the same embedded ZIP (SHA-256 recorded in `embedded_bundle_manifest.json`). Its 59 members were extracted and checked against the supplied full data inventory; the manifest's 10 source and 38 result hashes matched exactly. The baseline checkpoint is stored as a ZIP with identical uncompressed bytes to keep individual repository files small enough for GitHub browser upload. The four original model-array hashes were checked after restoring the checkpoint. All original numerical-check rows and archived result files are preserved. No new empirical conclusions have been substituted for the archived results.

The notebook initialization and rerun switches were changed to use the shared files, eliminating the four copies of the large base64 payload. Original analysis cells and their saved outputs remain unchanged. Notebook metadata records hashes of the original uploaded notebooks. The supplied requirements and original run manifest remain unchanged.

## Recovery from the October 20 review package

The embedded manifest describes the original notebook bundle. Its 25 absent paths were located in Market_Execution_Complete_Review_Package.zip. The three additional kernels are stored losslessly as individual ZIPs. Eleven older comparison files and run_all.py and run_part.py are restored byte for byte. Six LOBSTER CSVs and three README copies remain private. All 89 entries in the retained-data inventory were verified with the raw inputs present. The public check covers 80 entries. The three documentation files live in docs/, and READ_ME_FIRST.md lives beside its inventory. The historical START_HERE.md in original_exports describes the larger private package. Use the repository README for current paths.

The optional check_calibration.py comes from the same review package. check_inventory.py and check_notebooks.py are additional verification tools. The notebook check runs saved-mode code in fresh Python processes without changing stored outputs.

## Rerun scope

- `scripts/check_repository.py` verifies archived artifacts; `--models` also checks the four original model hashes.
- `scripts/run_study.py` is a new orchestration wrapper. It copies the runtime before rerunning, preserving the original archived source and results; it runs the original `experiments.py` functions and rebuilds shared summary tables/plots. Other parts and diagnostics stay archived unless explicitly recalculated. Original `manifest.json` in a rerun is archival provenance, not proof that newly generated files match the old hashes; consult `rerun_metadata.json` for rerun scope.
- Direct execution of original diagnostic scripts may overwrite archived files; use a working copy, not the original runtime. Recalibration requires raw LOBSTER files and network access. The original `recalibrate.py` includes a downloader and comparison with stored calibration; check raw-data hashes against `DATA_PROVENANCE.json` independently.
- Neither the full 400/800-repetition experiments nor new historical-data calibration were rerun as part of this repository packaging. The test scripts target integrity, numerical sanity and the ability to render archived analyses. The original run pinned Python 3.12 and specific package versions; testing in another environment does not establish exact reproduction of all experimental results.

## Scientific limitations

All hypothetical execution paths are simulated. The market calibration uses one day, with a 70%/30% clock-time split, not independent days. The Monte Carlo intervals condition on the simulator; the known finite kernels enable oracle calculations not available from real trajectories. Non-stationarity across trading days, fill priority, slippage and own-order effects are not independently validated. The comparison with Hanna retains rare high-risk selections and distinguishes checkpoint variance from total-budget MSE.

## December 10 packaging checks (historical)

- Verified SHA-256 integrity of all 59 original embedded artifacts, including all 38 main-study tables and all ten original Python source files.
- Restored the baseline checkpoint and verified the original array hashes for Specified, AAPL, AMZN and MSFT.
- Executed every code cell of the four reorganized notebooks with `RECOMPUTE = False` (in-process Python execution of the notebook cells).
- Passed all four new `unittest` cases, including policy overlap, pilot sampling, fitted values, oracle dynamic allocation and a small sequential DR calculation. The archive additionally contains 67 original numerical checks marked as passed; those historical checks were not independently rerun in full.
- Successfully ran Part III in a separate directory with two primary repetitions per condition across all four environments and regenerated summary tables and figures. Parts I, II and IV and supplementary diagnostics were read from the archive during this reduced test. The reduced results are not included among the archived thesis results.

These checks used Python 3.13.5, NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.3, numba 0.65.1 and matplotlib 3.10.8 available in the packaging environment. The original pinned requirements are preserved separately and have not been independently installed and tested here.
