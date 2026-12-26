"""Reproduce the signed-panel study. Only optional --football uses the network."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from scipy.special import expit

from ..signed import c_weights, pool, score, select
from ..weighting import WeightConfig
from .backtest import paired_interval

SEASONS = ("1920", "2021", "2122", "2223", "2324", "2425")
BOOKS = ("B365", "BW", "WH")
SCENARIOS = ("reversed", "aligned", "noise", "switch", "consensus")
CFG = WeightConfig()


def batch_forecasts(x, y, cutoff, known, current):
    """Evaluate the deployed rule and the same rule with inversion disabled."""
    info, models = select(x, y, cutoff, known, CFG)
    mean = current.mean(axis=1)
    c = current @ c_weights(x, y, CFG)

    def predict(route):
        return c if route == "C" else pool(current, models[route])

    return {
        "A": mean,
        "inverse": 1 - mean,
        "C": c,
        "route": info["route"],
        "no_flip": predict("positive" if info.get("positive_passed") else "C"),
        "F": predict(info["route"]),
    }, models.get(info["route"])


def replay(x, y, days, batches, first):
    """Freeze all methods at each batch start. Dates are integer day indices."""
    results = []
    for batch in np.unique(batches[first:]):
        test = batches == batch
        start = np.flatnonzero(test)[0]
        if start < first:
            raise ValueError("Warm-up boundary must align with a batch")
        a, b = x[:start], y[:start]
        if days[start - 1] >= days[start]:
            raise ValueError("Batch must contain entire days")
        forecasts, _ = batch_forecasts(a, b, days[:start], days[:start] + 0.99, x[test])
        results.append(
            pd.DataFrame({"outcome": y[test], "cluster": batch, **forecasts})
        )
    return pd.concat(results, ignore_index=True)


def summarize(frame):
    y = frame.outcome.to_numpy()
    scores = {
        m: score(frame[m].to_numpy(), y) for m in ("A", "inverse", "C", "no_flip", "F")
    }
    comparisons = {}
    for other in ("A", "C", "no_flip"):
        d = (frame.F - y) ** 2 - (frame[other] - y) ** 2
        ci = paired_interval(d, clusters=frame.cluster)
        comparisons["F-" + other] = {
            "difference": ci["mean_difference"],
            "ci95": ci["ci95"],
        }
    return {
        "events": len(frame),
        "clusters": int(frame.cluster.nunique()),
        "routes": dict(Counter(frame.route)),
        "scores": scores,
        "paired_brier": comparisons,
    }


def simulate(scenario, seed, n=440):
    rng = np.random.default_rng(seed)
    common, private, noise = rng.normal(size=(3, n))
    signal = 0.8 * common + 1.3 * private
    y = rng.binomial(1, expit(signal))
    crowd = 0.8 * common[:, None] + rng.normal(0, 0.45, size=(n, 4))
    expert = 1.3 * private + 0.25 * noise
    if scenario == "reversed":
        expert *= -1
    elif scenario == "noise":
        expert = 3 * noise
    elif scenario == "switch":
        expert[: n // 2] *= -1
    elif scenario == "consensus":
        crowd = signal[:, None] + rng.normal(0, 0.45, size=(n, 4))
        expert = signal + 0.45 * noise
    elif scenario != "aligned":
        raise ValueError("Unknown scenario")
    return expit(np.column_stack((crowd, expert))), y


def simulations():
    summary = {}
    for scenario in SCENARIOS:
        runs = []
        for seed in range(20):
            x, y = simulate(scenario, seed)
            days = np.arange(len(y))
            frame = replay(x, y, days, days // 20, 140)
            frame["cluster"] = seed
            runs.append(frame)
        summary[scenario] = summarize(pd.concat(runs, ignore_index=True))
    return summary


def football(directory):
    directory.mkdir(parents=True, exist_ok=True)
    sources = {}
    rows = []
    for season in SEASONS:
        path = directory / (season + ".csv")
        url = f"https://www.football-data.co.uk/mmz4281/{season}/E0.csv"
        if not path.exists():
            with urlopen(url, timeout=30) as response:
                raw = response.read()
            if b"FTR" not in raw[:1000]:
                raise ValueError(f"Unexpected content for {season}")
            path.write_bytes(raw)
        raw = path.read_bytes()
        data = pd.read_csv(BytesIO(raw), encoding="latin1")
        part = pd.DataFrame(
            {
                "season": season,
                "date": pd.to_datetime(data.Date, format="%d/%m/%Y"),
                "result": data.FTR,
            }
        )
        for book in BOOKS:
            odds = (
                data[[book + "C" + outcome for outcome in "HDA"]]
                .apply(pd.to_numeric, errors="coerce")
                .to_numpy(float)
            )
            valid = (np.isfinite(odds) & (odds > 1)).all(axis=1)
            inv = 1 / odds[valid]
            part.loc[valid, book] = inv[:, 0] / inv.sum(axis=1)
        clean = part[part.result.isin(["H", "D", "A"])].dropna()
        sources[season] = {
            "url": url,
            "sha256": sha256(raw).hexdigest(),
            "rows": len(part),
            "usable": len(clean),
        }
        rows.append(clean)
    full = pd.concat(rows, ignore_index=True).sort_values("date", kind="stable")
    days = (full.date - pd.Timestamp("1970-01-01")).dt.days.to_numpy()
    weeks = (days + 3) // 7
    first = int(full.season.isin(SEASONS[:2]).sum())
    frame = replay(
        full[list(BOOKS)].to_numpy(),
        (full.result == "H").to_numpy(int),
        days,
        weeks,
        first,
    )
    frame["season"] = full.season.to_numpy()[first:]
    return {
        "sources": sources,
        "warmup": first,
        **summarize(frame),
        "by_season": {
            s: {
                "events": len(g),
                "A": score(g.A, g.outcome),
                "F": score(g.F, g.outcome),
            }
            for s, g in frame.groupby("season")
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--football", action="store_true")
    parser.add_argument("--data-dir", type=Path, default=Path("data/football"))
    parser.add_argument(
        "--out", type=Path, default=Path("reports/generated/contrarian.json")
    )
    args = parser.parse_args()
    report = {"simulation": simulations()}
    if args.football:
        report["football"] = football(args.data_dir)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    print(args.out)


if __name__ == "__main__":
    main()
