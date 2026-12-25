"""Check the published estimates against a fresh local synthetic replay."""

import json
from math import isclose
from pathlib import Path

base = Path(__file__).resolve().parents[1] / "reports"


def read_run(directory):
    source = base / directory / "metrics.json"
    if not source.exists():
        raise SystemExit("Run python main.py demo before verifying the results.")
    return json.loads(source.read_text(encoding="utf-8"))


def compare(label, observed, reference):
    if not isclose(observed, reference, rel_tol=1e-8, abs_tol=1e-10):
        raise SystemExit(f"{label} differs from reference: {observed} vs {reference}")


def main():
    reference = read_run("reference")
    replay = read_run("demo")
    if replay["mode"] != "synthetic":
        raise SystemExit("Expected synthetic data.")
    compare("Event count", replay["scored_events"], reference["scored_events"])
    for model, scores in reference["metrics"].items():
        for key in ("n", "brier", "log_loss", "accuracy", "ece"):
            compare(f"{model} {key}", replay["metrics"][model][key], scores[key])
    for name, expected in reference["paired"].items():
        observed = replay["paired"][name]
        for key in ("n_events", "mean_difference"):
            compare(f"{name} {key}", observed[key], expected[key])
        for i in (0, 1):
            compare(f"{name} CI endpoint {i}", observed["ci95"][i], expected["ci95"][i])
    print("Synthetic event counts, scores and paired confidence intervals reproduced.")


if __name__ == "__main__":
    main()
