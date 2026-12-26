# When does reversing a forecast help?

**The bot learned to reverse an informative but backwards signal in simulation. Neither historical panel produced evidence for inversion.** On Polymarket the price alone was a stronger point estimate than any aggregate we tested. We found no demonstrated trading edge or tournament win.

[Implementation](../src/signed.py) · [Competition mode](../docs/USAGE.md#adaptive-competition-bot) · [Market results](reference/polymarket.json) · [Controls and football results](reference/contrarian.json)

## What a bad score tells us

If a source reports 90% and the event happens about 10% of the time, flipping it may be useful. If it happens 65% of the time, reducing confidence preserves its direction. Random guesses can also produce awful scores.

For binary outcome $y$ and forecast $p$, the Brier loss of the reverse minus that of the original is $(2p-1)(2y-1)$. Perfect reversal turns a loss of one into zero. That identity does **not** make every high-loss forecaster useful. New events must preserve the relationship. And a negative coefficient can correct for shared errors even if the source is individually competent.

## Polymarket replay

We evaluated 1,110 contracts across 951 event groups on July 25 through August 9, 2026. Lower is better for both scores. The AI panel contains eight price-blind models. The second variant adds the corresponding market price as a ninth input. Both runs use the same contracts.

| Method | Brier | Log loss |
| --- | ---: | ---: |
| Market price alone | **0.193093** | **0.566634** |
| F with AI and price | 0.193412 | 0.568563 |
| Equal average of AI and price | 0.207229 | 0.600514 |
| F with AI only | 0.211844 | 0.616152 |
| Equal AI average | 0.211908 | 0.616319 |
| Reverse of equal AI average | 0.394128 | 1.086589 |

**Including the price mattered.** With it, F selected the nonnegative fit every day and improved by 0.013817 Brier over the nine-input average. Relative to price alone, F lost 0.000319 with a paired 95% interval of [−0.002178, +0.002805]. The interval includes both improvement and deterioration. Without prices, F always used the regularized Brier baseline C and lost 0.018751 to the market [0.009863, 0.027762]. Disabling negative coefficients produced identical predictions in both variants.

The [replay](../src/evaluation/polymarket.py) uses Window B of [Krishnan, Kanchi, NS and Bhola (2026), *Sorting, Not Calibration*](https://huggingface.co/datasets/SuperAGI/llm-vs-prediction-markets). Credit to Polymarket and the **pmxt** order-book archive. Window B and the model calls are [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). These are our calculations from the filtered and joined data. The code pins the dataset revision and verifies file hashes.

- Start with 3,619 contracts. Keep 3,602 with eight successful final normal forecasts. Exclude ladders, revised end dates, flagged late news and prices outside [0.05, 0.95], leaving 1,855.
- Keep contracts on the first eligible forecast day per event to avoid learning from an earlier sibling. This leaves 1,677 contracts. Use July 15–24 as warm-up and score every subsequent eligible contract.
- Each UTC midnight freeze the model using only earlier resolutions. The first test day has 332 resolved training examples available before the internal split. No future outcomes enter model selection. This is our chronological replay, separate from the authors’ split.
- This is retrospective. The dataset authors collected question wording and rules after settlement. Text changes or model recall could contaminate the benchmark. The same historical calls were used for both variants. The live bot generates its own panel and does not automatically match markets to Metaculus questions.

## Controlled experiments

Each row scores 6,000 simulated predictions from 20 seeded runs. The first 140 events of each 440-event run are warm-up. Refit every 20 events. Four agents share a noisy signal. A fifth observes a different signal, its reverse, or noise. In the consensus control all five see noisy versions of the full signal.

| Scenario | Average A | Reverse A | Regularized C | F without flips | F | Signed selections |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Reversed fifth signal | .255606 | .290139 | .246384 | .232865 | **.182160** | 5,940 |
| Aligned fifth signal | .209769 | .335106 | .207736 | **.180419** | .180425 | 100 |
| High-confidence noise | .233973 | .317233 | **.231887** | .232546 | .232965 | 560 |
| Reversed until event 220, then aligned | .222373 | .322211 | .223432 | .221598 | **.220178** | 2,180 |
| Informed consensus | **.173817** | .469090 | .173822 | .174496 | .174503 | 20 |

The reversal control isolates the idea. F reduced Brier by 0.050705 versus the same system with negative coefficients disabled [−0.054725, −0.046215 for F minus that system]. Noise triggered false inversions. The informed crowd beat F by 0.000686. The change-of-direction experiment shows how quickly the advantage can shrink.

## Football odds cross-check

We normalized reciprocal home/draw/away closing odds separately for Bet365, Bwin and William Hill. The target was a home win. Draws and away wins both count as zero. We used the first two seasons for warm-up (760 matches) and scored 1,367 of 1,520 matches in 2021/22 through 2024/25. Missing quotes excluded 153 matches, including 141 in the final season. The study ends before 2025/26 because that file lacks the William Hill closing series.

The panel was frozen each Monday using prior weeks. F selected C on every match. Both F and A scored 0.203055 Brier to six decimal places, versus 0.382208 for the blind reverse. Closing prices are a proxy for a crowd and do not guarantee executable odds. Sources are [Football-Data](https://www.football-data.co.uk/englandm.php) and its [field definitions](https://www.football-data.co.uk/notes.txt). The saved output lists each source URL, file hash and coverage.

## How model F decides

1. Match the current versioned panel to complete earlier events with known outcomes. Reserve the most recent 30% (rounded down) or 40 events, whichever is larger, for validation. Keep tied cutoffs together. Purge fit rows whose latest available outcome arrived at or after the validation boundary. Require 80 fit examples. Use C when history is insufficient or fitting fails.
2. Fit two logistic models on the older outcomes. Both penalize departures from equal log-odds coefficients and a zero intercept with ridge strength 10. One requires nonnegative slopes. The other allows negative slopes. Because logit(1−p) equals −logit(p), a negative slope reverses that input. Clip inputs to [0.01, 0.99] and fitted forecasts to [0.005, 0.995].
3. Use the signed fit only if it has a negative slope, improves average natural log loss by more than 0.002 against **each** of A, C and the nonnegative fit, and matches or improves Brier against each. Otherwise use the nonnegative fit if it passes the same tests against A and C. Fall back to C in all other cases. The margin is a design choice, not a significance test.
4. Keep fitted coefficients fixed through validation. The fallback C uses all eligible history when forecasting. The history, selected method and coefficients are auditable. Logit coefficients need not sum to one. The dashboard uses normalized absolute coefficients for concentration.

Paired intervals use 2,000 percentile bootstrap samples with seed 42. The resampling units are Polymarket event groups, simulation seeds and football weeks. They describe uncertainty in the scored samples. They do not capture every dependence, model-selection risk or future regime change. No trading fees, fills, returns or leaderboard scores were simulated.

## Reproduce

From the repo root with Python 3.11 or 3.12, install the research extra to read Parquet. The simulation alone works with the standard install and no network access.

```bash
python -m pip install -e ".[research]"
python -m src.evaluation.contrarian
python -m src.evaluation.contrarian --football
python -m src.evaluation.polymarket
```

The final two commands download source files into ignored directories under `data/` on first use. Pass `--data-dir` to use a local cache. Results go to `reports/generated/` and the football run includes the simulation. Only aggregate results are committed. The next test should freeze these settings before collecting prospective forecasts on new questions.
