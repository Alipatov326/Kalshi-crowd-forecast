"""Chronological replay, paired evaluation and chronological parameter selection."""

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..aggregation import aggregate, history_stats, horizon_bucket, snapshots
from ..models import digest, dt, utc
from ..scoring import metrics
from ..weighting import WeightConfig


def paired_interval(differences, clusters=None, block_size=1, samples=2000, seed=42):
    d = np.asarray(differences, float)
    n = len(d)
    if n == 0:
        return None
    rng = np.random.default_rng(seed)
    draws = []
    if clusters is not None:
        labels = np.asarray(clusters)
        groups = [np.where(labels == k)[0] for k in dict.fromkeys(labels)]
        for _ in range(samples):
            indices = np.concatenate(
                [groups[j] for j in rng.integers(0, len(groups), len(groups))]
            )
            draws.append(float(d[indices].mean()))
    else:
        b = max(1, min(int(block_size), n))
        if b == 1:
            chunk = max(1, 1000000 // n)
            for i in range(0, samples, chunk):
                draws.extend(
                    d[rng.integers(0, n, (min(chunk, samples - i), n))].mean(axis=1)
                )
        else:
            for _ in range(samples):
                starts = rng.integers(0, n, int(np.ceil(n / b)))
                indices = np.concatenate([(s + np.arange(b)) % n for s in starts])[:n]
                draws.append(float(d[indices].mean()))
    return {
        "mean_difference": float(d.mean()),
        "ci95": np.quantile(draws, [0.025, 0.975]).tolist(),
        "n_events": n,
        "method": "cluster" if clusters is not None else f"circular-block-{block_size}",
    }


def run_backtest(db, config, as_of=None, save=True):
    cfg = WeightConfig(**config["weighting"])
    ev = config["evaluation"]
    as_of = utc(as_of)
    f, r = db.frames(config["mode"])
    snap = snapshots(f, ev)
    rows = []
    individual = []
    skipped = []
    known = (
        r[r.known_at <= as_of]
        .sort_values("known_at")
        .drop_duplicates("question_id", keep="last")
    )
    qrows = db.rows("SELECT * FROM questions ORDER BY close_time,id")
    eligible_events = 0
    for q in qrows:
        cut = dt(q["close_time"]) - pd.Timedelta(hours=ev["cutoff_lead_hours"])
        if cut >= dt(as_of):
            continue
        rr = known[known.question_id == q["id"]]
        if rr.empty:
            continue
        # Do not evaluate forecast cutoffs after an early outcome was available.
        if not r[(r.question_id == q["id"]) & (r.known_at <= utc(cut))].empty:
            continue
        if f[f.question_id == q["id"]].empty:
            continue
        eligible_events += 1
        panel_rows = snap[snap.question_id == q["id"]]
        panel = dict(zip(panel_rows.forecaster_key, panel_rows.probability))
        if len(panel) < cfg.min_forecasters:
            skipped.append(q["id"])
            continue
        outcome = int(rr.iloc[0].outcome)
        horizon = (dt(q["resolve_time"]) - cut).total_seconds() / 3600
        stats, hist = history_stats(
            f,
            r,
            panel,
            cut.isoformat(),
            cfg,
            ev,
            q["id"],
            q["category"],
            horizon,
            prepared=snap,
            return_history=True,
        )
        out = aggregate(panel, stats, cfg, hist, config)
        established = [k for k in panel if stats[k]["n"] >= cfg.min_history]
        # The winner is selected ONLY from data available before this cutoff.
        best = (
            min(established, key=lambda k: (stats[k]["brier"], k))
            if established
            else None
        )
        row = {
            "question_id": q["id"],
            "cutoff": utc(cut),
            "outcome": outcome,
            "category": q["category"],
            "horizon": horizon_bucket(horizon),
            "cluster": q["cluster"] or q["id"],
            **{m: v["probability"] for m, v in out.items()},
            "inverse": 1 - out["A"]["probability"],
            "route_F": out["F"]["diagnostics"]["route"],
            "diagnostics_F": json.dumps(out["F"]["diagnostics"], sort_keys=True),
            "coefficients_F": json.dumps(out["F"]["weights"], sort_keys=True),
            "best_historical": panel[best] if best else None,
            "selected_agent": best,
            "concentration": out["C"]["concentration"],
            "weights": out["C"]["weights"],
        }
        rows.append(row)
        for k, p in panel.items():
            individual.append(
                {
                    "question_id": q["id"],
                    "agent": k,
                    "probability": p,
                    "outcome": outcome,
                    "error": p - outcome,
                }
            )
    table = pd.DataFrame(rows)
    ind = pd.DataFrame(individual)
    report = {
        "mode": config["mode"],
        "as_of": as_of,
        "eligible_events": eligible_events,
        "scored_events": len(rows),
        "coverage": len(rows) / eligible_events if eligible_events else 0,
        "skipped_questions": skipped,
        "coverage_denominator": "Resolved events with at least one record in this data mode and an outcome-unknown cutoff; excludes wholly unobserved events.",
        "metrics": {},
        "paired": {},
        "by_category": {},
        "by_horizon": {},
        "individual": {},
        "matched_individual": {},
    }
    if rows:
        report["routes_F"] = table.route_F.value_counts().to_dict()
        for m in ("A", "B", "C", "F", "inverse", "best_historical"):
            mask = table[m].notna()
            report["metrics"][m] = metrics(
                table.loc[mask, m], table.loc[mask, "outcome"]
            )
        for m, baseline in (
            ("B", "A"),
            ("C", "A"),
            ("F", "A"),
            ("F", "C"),
            ("F", "inverse"),
        ):
            delta = (table[m] - table.outcome) ** 2 - (
                table[baseline] - table.outcome
            ) ** 2
            report["paired"][f"{m}-{baseline}"] = paired_interval(
                delta,
                table.cluster if ev.get("cluster_bootstrap", False) else None,
                ev["bootstrap_block_size"],
                ev["bootstrap_samples"],
                ev["seed"],
            )
        matched = table.best_historical.notna()
        if matched.any():
            d = (table.loc[matched, "C"] - table.loc[matched, "outcome"]) ** 2 - (
                table.loc[matched, "best_historical"] - table.loc[matched, "outcome"]
            ) ** 2
            report["paired"]["C-best_historical"] = paired_interval(
                d,
                block_size=ev["bootstrap_block_size"],
                samples=ev["bootstrap_samples"],
                seed=ev["seed"],
            )
        for column in ("category", "horizon"):
            for value, g in table.groupby(column):
                report[f"by_{column}"][str(value)] = {
                    m: metrics(g[m], g.outcome) for m in ("A", "B", "C", "F", "inverse")
                }
        for a, g in ind.groupby("agent"):
            report["individual"][a] = {
                **metrics(g.probability, g.outcome),
                "coverage_on_aggregate_events": len(g) / len(table),
            }
        # Intersection across every version represented; low intersection is reported, not hidden.
        pivot = ind.pivot(
            index="question_id", columns="agent", values="probability"
        ).dropna()
        outcomes = table.set_index("question_id").outcome
        for a in pivot:
            report["matched_individual"][a] = metrics(
                pivot[a], outcomes.loc[pivot.index]
            )
        errors = ind.pivot(index="question_id", columns="agent", values="error")
        report["error_correlation"] = json.loads(errors.corr(min_periods=3).to_json())
        report["error_correlation_counts"] = (
            errors.notna().astype(int).T @ errors.notna().astype(int)
        ).to_dict()
        report["mean_weight_concentration"] = float(table.concentration.mean())
    if save:
        rid = digest([config, as_of])
        db.conn.execute(
            "INSERT OR REPLACE INTO backtest_results VALUES (?,?,?,?,?)",
            (rid, utc(), config["mode"], json.dumps(config), json.dumps(report)),
        )
        db.conn.commit()
    return report, table, ind


def optimize(db, config, validation_start, validation_end):
    """Grid search using ONLY outcomes known before validation_end; no test evaluation."""
    from copy import deepcopy

    start, end = utc(validation_start), utc(validation_end)
    if start >= end:
        raise ValueError("validation_start must precede validation_end")
    candidates = []
    for alpha, epsilon, strength in itertools.product(
        (0.5, 1.0, 2.0), (0.01, 0.02, 0.05), (10.0, 20.0, 50.0)
    ):
        c = deepcopy(config)
        c["weighting"].update(alpha=alpha, epsilon=epsilon, prior_strength=strength)
        _, t, _ = run_backtest(db, c, as_of=end, save=False)
        if t.empty:
            continue
        t = t[(t.cutoff >= start) & (t.cutoff < end)]
        if len(t) < 10:
            continue
        candidates.append(
            {
                "alpha": alpha,
                "epsilon": epsilon,
                "prior_strength": strength,
                "validation_brier": float(((t.C - t.outcome) ** 2).mean()),
                "n": len(t),
            }
        )
    if not candidates:
        raise ValueError("Need at least 10 eligible resolved validation events")
    return {
        "validation_start": start,
        "validation_end": end,
        "winner": min(candidates, key=lambda x: x["validation_brier"]),
        "candidates": candidates,
        "warning": "Freeze these parameters before collecting/evaluating a later test period; this is validation performance.",
    }


def write_report(report, table, ind, directory):
    p = Path(directory)
    p.mkdir(parents=True, exist_ok=True)
    (p / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    table.to_csv(p / "events.csv", index=False)
    ind.to_csv(p / "individuals.csv", index=False)
    return p
