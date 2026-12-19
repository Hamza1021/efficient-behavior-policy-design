# Original LOBSTER data used in the empirical study

This archive contains the six original CSVs used for calibration: one message file and one five-level order-book file for each of AAPL, AMZN, and MSFT, all from 21 June 2012.

Open market_execution_runtime/raw/ and then the relevant stock folder. Each folder also contains the original LOBSTER README explaining the columns. CSVs have no header row. Each message row corresponds to the same row in its order-book file.

| Stock | Rows in each CSV | Message columns | Order-book columns |
|---|---:|---:|---:|
| AAPL | 301,587 | 6 | 20 |
| AMZN | 155,935 | 6 | 20 |
| MSFT | 595,800 | 6 | 20 |

DATA_PROVENANCE.json records original download URLs, sizes, row counts and checksums. DATA_DICTIONARY.md explains raw fields and the derived study data; derived data mentioned there are provided in the separate Empirical_Study_All_Retained_Data.zip download.

These are one-day historical market observations. The study's execution trajectories were simulated. No multi-day SPY data were used in these four study parts. The CSV bytes have been preserved without editing.
