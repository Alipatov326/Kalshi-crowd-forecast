# Synthetic demonstration results

The simulator used seed 42 and generated 240 events. These results describe the simulated panel. Live tournament performance remains unknown.

[Methods](RESEARCH_REPORT.md) · [Reference metrics](reference/metrics.json) · [Validation grid](reference/validation_search.json)

| Model | N | Brier | Log loss | Brier skill vs .5 | Accuracy | ECE |
|---|---:|---:|---:|---:|---:|---:|
| A | 240 | 0.207461 | 0.602100 | 0.1702 | 0.6667 | 0.0743 |
| B | 240 | 0.206871 | 0.600854 | 0.1725 | 0.6708 | 0.0714 |
| C | 240 | 0.207066 | 0.601232 | 0.1717 | 0.6667 | 0.0639 |
| best_historical | 210 | 0.214956 | 0.623939 | 0.1402 | 0.6810 | 0.0939 |

Best-historical results use only its available subset, so compare through the paired results below.

| Paired difference | Mean | 95% interval | N |
|---|---:|---|---:|
| B-A | -0.000589 | [-0.001248, 0.000037] | 240 |
| C-A | -0.000395 | [-0.000987, 0.000145] | 240 |
| C-best_historical | -0.006429 | [-0.020347, 0.007539] | 210 |

Negative differences favor the first model. All intervals include zero. This sample does not establish a reliable advantage. Intervals use 2,000 paired event bootstrap resamples; seed 42. Optional block/cluster analyses are available in configuration.

Full matched-panel intersection: 162 events.
