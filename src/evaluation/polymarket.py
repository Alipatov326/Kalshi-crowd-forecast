"""Research replay on Krishnan et al. (2026), Window B. See reports/CONTRARIAN.md."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

from ..signed import score
from .backtest import paired_interval
from .contrarian import batch_forecasts, summarize

REVISION = "da455cd2b82cc0f43b03e72a181076d072dc58a1"
HASHES = {
    "runs/calls.parquet": "4dfb505c2379cea66e38068493c6e32ab9a6d9eef663904d68000e8d3b7f2b3f",
    "benchmark/window_b/market_moments.parquet": "5ec050500668cbcd82649847f9c1923e9abf9509a687cfa2d2f7f3c188158c26",
    "benchmark/window_b/moment_outcomes.parquet": "b052ce5a5cf4d1156bf602a8f76ecb9e2cd449ad2974c742085de7af354b0bc6",
}
FIRST = pd.Timestamp("2026-07-25", tz="UTC")


def load(directory):
    for name, checksum in HASHES.items():
        path = directory / name
        if not path.exists():
            url = f"https://huggingface.co/datasets/SuperAGI/llm-vs-prediction-markets/resolve/{REVISION}/{name}"
            with urlopen(url, timeout=120) as response:
                data = response.read()
            if sha256(data).hexdigest() != checksum:
                raise ValueError(f"Unexpected download for {name}")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        elif sha256(path.read_bytes()).hexdigest() != checksum:
            raise ValueError(f"Unexpected file for {name}")

    ids = ["row_id", "venue_market_id", "forecast_ts"]
    calls = pd.read_parquet(
        directory / "runs/calls.parquet",
        columns=ids
        + ["window", "mode", "model", "parsed_probability", "final", "status"],
    )
    calls = calls[
        (calls.window == "B")
        & (calls["mode"] == "normal")
        & (calls.final == 1)
        & calls.status.isin(["ok", "ok_after_retry"])
    ]
    panel = calls.pivot(index=ids, columns="model", values="parsed_probability")
    models = panel.columns.tolist()
    root = directory / "benchmark/window_b"
    market = pd.read_parquet(
        root / "market_moments.parquet",
        columns=ids
        + ["price_yes", "is_ladder", "end_date_revised", "news_dateline_after_capture"],
    )
    outcomes = pd.read_parquet(
        root / "moment_outcomes.parquet",
        columns=["row_id", "source_event_id", "resolved_at", "outcome_yes"],
    )
    data = (
        market.merge(outcomes, on="row_id", validate="1:1")
        .merge(panel, on=ids, validate="1:1")
        .dropna(subset=models)
    )
    counts = {"source": len(market), "complete": len(data)}
    data = data[
        (data.is_ladder == 0)
        & (data.end_date_revised == 0)
        & (data.news_dateline_after_capture == 0)
        & data.price_yes.between(0.05, 0.95)
    ].copy()
    counts["screened"] = len(data)
    for col in ("forecast_ts", "resolved_at"):
        data[col] = pd.to_datetime(data[col], utc=True)
    data["day"] = data.forecast_ts.dt.floor("D")
    data["cluster"] = data.source_event_id.fillna(data.venue_market_id)
    data = data[data.forecast_ts < data.resolved_at].sort_values(
        ["forecast_ts", "row_id"]
    )
    # Keep related contracts together. Prevent an early sibling teaching a later one.
    data = data[data.day == data.groupby("cluster").day.transform("min")]
    counts["first_event_day"] = len(data)
    if (
        len(models) != 8
        or not data[models].apply(lambda x: x.between(0, 1)).all().all()
    ):
        raise ValueError("Unexpected panel")
    return data, models, counts


def run(data, columns):
    frames = []
    audits = []
    for day, test in data[data.day >= FIRST].groupby("day"):
        train = data[data.resolved_at < day]
        x = train[columns].to_numpy(float)
        y = train.outcome_yes.to_numpy()

        cutoff = (train.forecast_ts - FIRST).dt.total_seconds().to_numpy() / 86400
        known = (train.resolved_at - FIRST).dt.total_seconds().to_numpy() / 86400
        forecasts, beta = batch_forecasts(
            x, y, cutoff, known, test[columns].to_numpy(float)
        )
        frames.append(
            pd.DataFrame(
                {
                    "cluster": test.cluster,
                    "outcome": test.outcome_yes,
                    "market": test.price_yes,
                    **forecasts,
                }
            )
        )
        reversed_models = []
        if forecasts["route"] == "signed":
            reversed_models = [k for k, v in zip(columns, beta[1:]) if v < 0]
        audits.append(
            {
                "date": str(day.date()),
                "available": len(y),
                "tested": len(test),
                "route": forecasts["route"],
                "negative": reversed_models,
            }
        )
    df = pd.concat(frames, ignore_index=True)
    report = summarize(df)
    report["scores"]["market"] = score(df.market, df.outcome)
    diff = (df.F - df.outcome) ** 2 - (df.market - df.outcome) ** 2
    interval = paired_interval(diff, clusters=df.cluster)
    report["paired_brier"]["F-market"] = {
        "difference": interval["mean_difference"],
        "ci95": interval["ci95"],
    }
    report["daily"] = audits
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/polymarket"))
    parser.add_argument(
        "--out", type=Path, default=Path("reports/generated/polymarket.json")
    )
    args = parser.parse_args()
    data, models, counts = load(args.data_dir)
    report = {
        "revision": REVISION,
        "models": models,
        "counts": counts,
        "blind": run(data, models),
        "including_market": run(data, models + ["price_yes"]),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    print(args.out)


if __name__ == "__main__":
    main()
