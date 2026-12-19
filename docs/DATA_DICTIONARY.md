# Historical inputs and derived data

The official `LOBSTER_SampleFiles_ReadMe.txt` supplied beside each stock's CSVs is the authoritative raw-file field description. Files have no header row. A message and its order-book file have matching row counts; book row i records the book after message i. Calibration uses the previous book row as the pre-event queue state.

## Message files (six columns)

| Position | Field | Meaning |
|---|---|---|
| 1 | Time | Seconds after midnight, with fractional seconds. |
| 2 | Event type | 1 new limit order; 2 partial cancellation; 3 deletion; 4 visible execution; 5 hidden execution; 7 halt indicator. |
| 3 | Order ID | Order reference identifier. |
| 4 | Size | Number of shares. |
| 5 | Price | US-dollar price multiplied by 10,000. |
| 6 | Direction | +1 buy-side order; -1 sell-side order. A sell-side execution is a buyer-initiated trade. |

## Order-book files (20 columns)

For each of levels 1 through 5, columns repeat: ask price, ask size, bid price, bid size. Prices use the same 10,000 scaling; sizes are shares. Only the first four columns (best quotes) enter the finite queue calibration. The original README describes missing-level sentinel values and halt rows.

## Estimated quantities

`calibration.json` records, for each stock: depth-bin thresholds (`edges`); representative bid/ask depths (`representatives`); queue cap; shares per lot (`unit_shares`); nine-state/eight-event rates (`rates`); size marks for six queue events (`marks`); queue reset probabilities after upward/downward price changes (`reset_prob`); initial state probabilities; median spread, tick, and price-move sizes; calibration/holdout times; and raw-file hashes.

The eight event categories, in order, are bid addition, bid cancellation/deletion, bid visible execution, ask addition, ask cancellation/deletion, ask visible execution, external upward price move, and external downward price move. The six size-mark distributions follow the first six categories. State index is `3 * bid_bin + ask_bin`, with bins 0, 1, 2. Full implementation details, filtering, smoothing and quantization are in `market_execution_runtime/calibrate.py`.

Passive priority, cancellation allocation, own-order effects, fees, compulsory deadline completion and sensitivity slippage remain execution assumptions in `legacy_core.py`; they are not validated realized executions from the historical files.

## Result files

The result CSVs have named headers. Common columns: `model` (Specified/AAPL/AMZN/MSFT), `rep` (repetition), `m` (pilot count), `B` (design count), `n` (fresh final count), `N` (total budget), `C` (per-contribution fitted-DR variance), `integrated_mse`, `raw_mse`, and `_mcse` (Monte Carlo standard error of a reported average). The exact columns vary by experiment; `TABLE_AND_FIGURE_MAP.csv` identifies their uses. Costs are basis points per original parent-order share; variance and MSE have squared-basis-point units.

Baseline candidate indices in Parts II/III are lexicographic over `{-1,-0.5,0,0.5,1}^2`: index 12 is `(0,0)`, index 7 is `(-0.5,0)`, and index 24 is `(1,1)`. Part IV optimizes the full square, and Part I's statewise oracle is a richer class.
