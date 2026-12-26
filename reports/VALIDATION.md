# Validation record

## Adaptive bot v0.2.0 on 2026-12-25

All 51 tests passed under Linux and Python 3.12.16. The new cases cover reversal, late resolutions, validation isolation, version changes, missing forecasts, optimizer failure, agent-specific models, HTTP 204 and mocked submission. The dashboard rendered all four Brier metrics in Streamlit AppTest. The offline JSON example ran without credentials.

The original demo checks passed. Both new [study](CONTRARIAN.md) JSON outputs reproduced byte for byte using the cached data, NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0, PyArrow 25.0.1 and a single OpenBLAS thread. Live paid generation, submissions and trading were outside this test.

## Original repository reproduction on 2026-12-25

All 40 tests passed on Linux with Python 3.12.16. A clean synthetic replay reproduced every field in the [original metrics](reference/metrics.json) except the run timestamp. The [verification script](../scripts/verify_demo.py) checks the published scores and paired intervals. Live services were outside this run.

## Original implementation checks

Executed on 2026-11-24, Linux, Python 3.12.14. Direct dependency versions are recorded in `requirements-tested.txt`.

| Check | Observed result |
|---|---|
| `python -m unittest discover -s tests -v` | 40 tests passed |
| Python compilation of source, CLI, dashboard, scripts and tests | Passed |
| Credential-free seeded demo | 240 events, CSV and SQLite generated, A/B/C backtest completed |
| Streamlit AppTest initial rendering | No exceptions; expected Brier, coverage and cost metrics rendered |
| Dashboard alpha slider | Recomputed without exceptions |
| Dashboard category filter | Recomputed without exceptions |
| Dashboard empty AI data view | No exceptions |
| CLI init, scores, weights, sample CSV import, JSON export, backtest | Passed with JSON output |
| Chronological optimization | 27 candidates evaluated; 83 validation events between 2025-03-01 and 2025-06-01, resolved by validation end |
| CSV/JSON round trips and duplicate handling | Passed |
| Mocked Metaculus auth/list/forecast/private-comment request formats | Passed |
| Mocked provider panel, failures and submission journal | Passed |

Tests cover known Brier scores; normalization; caps; shrinkage; inverse and exponential weighting; zero/new histories; missing agents; unresolved outcomes; duplicate records; invalid probabilities; timezone normalization; updates counted once; mode isolation; delayed and revised outcomes; version changes; prevention of double-counted identities; rolling/decayed histories; matched histories; budget accounting; future-data invariance in replay; API errors; dry-run; duplicate submissions; forecast/comment uncertainty; unsupported/redacted questions; market orientation; and title-only match rejection.

No real Metaculus token, provider key or paid forecasting call was used. No forecast or comment was sent to Metaculus. API compatibility is based on inspected official documentation and mocked tests, not a successful live credentialed session. Live provider research quality, account authorization, current remote quotas and remote quote freshness remain unverified. Windows/Python 3.11 CI configuration is supplied, but this environment did not execute those matrix jobs.

The optimization run is a smoke test of chronological validation, not an independently validated model selection result. Its winner is not automatically applied to live config. Demo confidence intervals include zero for both weighted-vs-equal comparisons. Do not report the demo as evidence of competitive advantage.
