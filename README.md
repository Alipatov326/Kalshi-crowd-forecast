# Crowd Forecast

**Does giving more weight to historically accurate forecasters improve a crowd prediction?** This Python project compares three ways to combine binary forecasts. It replays each question in chronological order, using only outcomes available at the time.

[Results](reports/DEMO_RESULTS.md) · [Research methods](reports/RESEARCH_REPORT.md) · [Setup and CLI](docs/USAGE.md) · [Validation](reports/VALIDATION.md)

## Findings from 240 simulated events

Both weighting methods slightly reduced the average Brier score. **The evidence is inconclusive.** Both 95% confidence intervals include zero, so this run is consistent with a small improvement or a small loss. Lower scores are better.

| Method | Mean Brier | Difference vs. equal weights | Paired 95% interval |
| --- | ---: | ---: | ---: |
| A · Equal weights | 0.207461 | Reference | |
| B · Inverse Brier | 0.206871 | −0.000589 | [−0.001248, +0.000037] |
| C · Regularized inverse Brier | 0.207066 | −0.000395 | [−0.000987, +0.000145] |

![Paired Brier differences for both weighted models. Both intervals cross zero.](reports/reference/paired-brier.svg)

Six simulated forecasters share a common source of error and differ in accuracy. Each can miss a question. All six answered 162 of the 240 questions. The comparison above uses the same available panel for all three methods on each event. The experiment makes no claim about live tournament performance.

## Reproduce the experiment

Use Python 3.11 or 3.12 in a virtual environment. The demo runs locally without API keys. The [setup guide](docs/USAGE.md) includes Windows PowerShell instructions.

```bash
git clone https://github.com/Alipatov326/crowd-forecast.git
cd crowd-forecast
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python main.py demo
python scripts/verify_demo.py
python -m streamlit run dashboard.py
```

The demo generates forecasts, a SQLite database, and event-level CSVs under `data/` and `reports/demo/`. The verification script checks key results against the [saved reference run](reports/reference/metrics.json). The dashboard lets you vary the weighting parameters and inspect individual forecasts, calibration and error correlations.

## How weights are estimated

For each forecaster, the Brier score is the mean squared error between its probability and the binary outcome. Model B uses weights proportional to $(BS_i + 0.02)^{-1}$ once a forecaster has 20 eligible observations. Until then, it assigns the prior score of 0.25.

Model C blends the observed score with the equivalent of 20 prior observations before applying the same inverse transformation.

$$
\widetilde{BS}_i = \frac{N_i BS_i + 20(0.25)}{N_i + 20}
$$

Only the last eligible prediction per identity enters each event. Updates do not increase the sample size. The [backtest](src/evaluation/backtest.py) compares paired losses and also tracks the best individual chosen from past observations.

## Code and data

| Path | Contents |
| --- | --- |
| [Weighting](src/weighting.py) and [aggregation](src/aggregation.py) | Score shrinkage, caps, missing predictions and historical cutoffs |
| [Simulator](src/demo.py) and [configuration](config.yaml) | Reproducible synthetic panel and configurable defaults |
| [Evaluation](src/evaluation/) | Walk-forward replay, bootstrap intervals and chronological tuning |
| [Connectors](src/connectors/) and [tournament runner](src/tournament/runner.py) | Metaculus integration, optional market quotes and submission journal |
| [Tests](tests/) | Numerical checks, leakage prevention and mocked API behavior |
| [Research report](reports/RESEARCH_REPORT.md) | Data access, experimental design, limitations and sources |

## Live integration status

The adapter supports individual binary questions. Network integrations were tested with mocks. Live account access, forecasts and competition submissions remain unverified. Tournament commands default to dry-run. AI calls can still incur charges. The market agent abstains unless supplied with verified evidence, and automatic contract matching is unfinished. See the [usage guide](docs/USAGE.md) before configuring credentials.
