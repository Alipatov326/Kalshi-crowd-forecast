"""One snapshot per forecaster/event, using only resolutions known by as_of."""

from datetime import timedelta

import numpy as np
import pandas as pd

from .models import dt, utc
from .signed import SignedConfig, signed_forecast
from .weighting import weights


def horizon_bucket(hours):
    return "0-7d" if hours <= 168 else ("7-30d" if hours <= 720 else "30d+")


def snapshots(f, evaluation):
    if f.empty:
        return f.copy()
    x = f.copy()
    cutoff = pd.to_datetime(x.close_time, utc=True) - pd.to_timedelta(
        evaluation["cutoff_lead_hours"], unit="h"
    )
    ts = pd.to_datetime(x.timestamp, utc=True)
    x = x[
        (ts < cutoff)
        & ((cutoff - ts).dt.total_seconds() / 3600 <= evaluation["max_staleness_hours"])
    ]
    x["identity"] = x.forecaster_key.str.rsplit("@", n=1).str[0]
    return (
        x.sort_values(["timestamp", "id"])
        .drop_duplicates(["question_id", "identity"], keep="last")
        .drop(columns="identity")
    )


def current_panel(f, qid, as_of, max_staleness_hours=168):
    if f.empty:
        return {}
    as_of = utc(as_of)
    x = f[(f.question_id == str(qid)) & (f.timestamp <= as_of)]
    x = x[
        pd.to_datetime(x.timestamp, utc=True)
        >= dt(as_of) - timedelta(hours=max_staleness_hours)
    ]
    x = x.copy()
    x["identity"] = x.forecaster_key.str.rsplit("@", n=1).str[0]
    x = x.sort_values(["timestamp", "id"]).drop_duplicates("identity", keep="last")
    return dict(zip(x.forecaster_key, x.probability))


def history_stats(
    f,
    r,
    keys,
    as_of,
    cfg,
    evaluation,
    exclude_qid=None,
    category=None,
    horizon=None,
    prepared=None,
    return_history=False,
):
    as_of = utc(as_of)
    hist = snapshots(f, evaluation) if prepared is None else prepared.copy()
    available = (
        r[r.known_at < as_of]
        .sort_values("known_at")
        .drop_duplicates("question_id", keep="last")
        if not r.empty
        else r
    )
    hist = hist[
        (hist.timestamp < as_of)
        & (hist.question_id != str(exclude_qid))
        & hist.forecaster_key.isin(keys)
    ]
    # A completed evaluation cutoff is required, even for early resolutions.
    hist = hist[
        pd.to_datetime(hist.close_time, utc=True)
        - pd.to_timedelta(evaluation["cutoff_lead_hours"], unit="h")
        < dt(as_of)
    ]
    hist = hist.merge(
        available[["question_id", "outcome", "known_at"]], on="question_id", how="inner"
    )
    hist = hist[hist.timestamp < hist.known_at]
    if cfg.rolling_days is not None:
        hist = hist[
            pd.to_datetime(hist.known_at, utc=True)
            >= dt(as_of) - timedelta(days=cfg.rolling_days)
        ]
    if cfg.category_specific:
        hist = hist[hist.category == category]
    if cfg.horizon_specific:
        hist = hist[
            hist.horizon_hours.map(horizon_bucket) == horizon_bucket(horizon or 0)
        ]
    if cfg.matched_history and len(keys) > 1:
        counts = hist.groupby("question_id").forecaster_key.nunique()
        hist = hist[hist.question_id.isin(counts[counts == len(keys)].index)]
    result = {}
    for k in sorted(keys):
        h = hist[hist.forecaster_key == k]
        n = len(h)
        if n:
            loss = (h.probability.to_numpy() - h.outcome.to_numpy()) ** 2
            a = np.ones(n)
            if cfg.half_life_days is not None:
                age = (
                    dt(as_of) - pd.to_datetime(h.known_at, utc=True)
                ).dt.total_seconds().to_numpy() / 86400
                a = np.exp2(-age / cfg.half_life_days)
            neff = float(a.sum())
            bs = (
                float(np.average(loss, weights=a)) if neff > 1e-300 else cfg.prior_brier
            )
        else:
            neff = 0.0
            bs = cfg.prior_brier
        result[k] = {
            "n": n,
            "effective_n": neff,
            "brier": bs,
            "brier_skill": 1 - bs / 0.25 if n else None,
        }
    return (result, hist) if return_history else result


def aggregate(panel, stats, cfg, history=None, config=None):
    if set(panel) != set(stats):
        raise ValueError("Stats must match available panel")
    out = {}
    for model in ("A", "B", "C"):
        w = weights(stats, cfg, model)
        out[model] = {
            "probability": float(sum(panel[k] * v for k, v in w.items())),
            "weights": w,
            "concentration": sum(v * v for v in w.values()),
            "effective_panel_size": 1 / sum(v * v for v in w.values()),
        }
    if history is not None:
        if config is None:
            raise ValueError("Supply configuration for historical aggregation")
        out["F"] = signed_forecast(
            panel,
            history,
            out["C"],
            cfg,
            SignedConfig(**config.get("signed", {})),
            config["evaluation"]["cutoff_lead_hours"],
        )
    return out


def forecast_existing(db, qid, as_of, config):
    from .weighting import WeightConfig

    cfg = WeightConfig(**config["weighting"])
    f, r = db.frames(config["mode"])
    as_of = utc(as_of)
    q = db.rows("SELECT * FROM questions WHERE id=?", (str(qid),))
    if not q:
        raise ValueError("Unknown question")
    q = q[0]
    if dt(as_of) >= dt(q["close_time"]):
        raise ValueError("Question has closed")
    if not r[(r.question_id == str(qid)) & (r.known_at <= as_of)].empty:
        raise ValueError("Outcome already known")
    panel = current_panel(f, qid, as_of, config["evaluation"]["max_staleness_hours"])
    stats, hist = history_stats(
        f,
        r,
        panel,
        as_of,
        cfg,
        config["evaluation"],
        qid,
        q["category"],
        (dt(q["resolve_time"]) - dt(as_of)).total_seconds() / 3600,
        return_history=True,
    )
    out = aggregate(panel, stats, cfg, hist, config)
    for m, v in out.items():
        v["id"] = db.save_aggregate(
            str(qid),
            as_of,
            m,
            v["probability"],
            config["mode"],
            {**config, "selection": v["diagnostics"]} if m == "F" else config,
            panel,
            v["weights"],
            stats,
        )
    return {
        "question_id": str(qid),
        "as_of": as_of,
        "panel": panel,
        "stats": stats,
        "aggregates": out,
    }
