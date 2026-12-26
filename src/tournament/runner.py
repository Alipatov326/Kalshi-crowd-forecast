"""Single-account submissions with a durable write-ahead journal."""

from .. import __version__
from ..aggregation import forecast_existing
from ..forecasters.panel import run_panel
from ..models import utc


def explanation(db, result, selected):
    entry = result["aggregates"][selected]
    info = entry.get("diagnostics", {})
    parts = [
        f"Crowd Forecast v{__version__} | Model {selected} | P(YES)={entry['probability']:.6f}",
        "Panel calls may have correlated errors. No Metaculus community forecast supplied.",
        "Historical scores use one forecast per event at a fixed cutoff and only outcomes available before this forecast.",
    ]
    if info:
        parts.append(
            f"F selected {info['route']} ({info['reason']}) with {info['matched']} matched events."
        )
        if info["scale"] == "logit":
            parts.append(
                f"Log-odds coefficients, intercept {info['intercept']:.4f}. Negative values reverse a signal. Trained on {info['n_fit']} events and validated on {info['n_validation']}."
            )
    parts.extend(
        [
            "",
            "| Agent | Probability | Coefficient | Eligible history | Historical Brier |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    evidence = []
    for key, p in result["panel"].items():
        s = result["stats"][key]
        w = result["aggregates"][selected]["weights"][key]
        parts.append(f"| {key} | {p:.4f} | {w:.4f} | {s['n']} | {s['brier']:.4f} |")
        rows = db.rows(
            "SELECT reasoning,sources_json FROM forecasts WHERE question_id=? AND forecaster_key=? AND timestamp<=? ORDER BY timestamp DESC LIMIT 1",
            (result["question_id"], key, result["as_of"]),
        )
        if rows:
            evidence.append(
                "\n"
                + key
                + ": "
                + rows[0]["reasoning"]
                + "\nSources: "
                + rows[0]["sources_json"]
            )
    return "\n".join(parts + evidence)


def submit_result(db, api, q, result, config, submit=False):
    selected = config["metaculus"]["submission_model"]
    entry = result["aggregates"][selected]
    if not submit:
        return {
            "status": "dry-run",
            "model": selected,
            "explanation": explanation(db, result, selected),
            "probability": entry["probability"],
            "question_id": q.id,
        }
    if config["mode"] != "ai":
        raise ValueError(
            "Tournament submission only supports prospectively generated AI forecasts"
        )
    if selected not in ("A", "B", "C", "F"):
        raise ValueError("Invalid submission model")
    if not 0.001 <= entry["probability"] <= 0.999:
        raise ValueError(
            "Metaculus probability must be between .001 and .999; no silent clipping"
        )
    old = db.rows("SELECT * FROM tournament_submissions WHERE question_id=?", (q.id,))
    if old:
        return {
            "status": "blocked-existing-journal",
            "journal_status": old[0]["status"],
            "question_id": q.id,
        }
    fresh = api.post(q.post_id)
    api.check_open(fresh)
    fresh_q = api.parse_post(fresh)
    if fresh_q.id != q.id:
        raise ValueError("Post/question mismatch")
    if fresh_q.criteria != q.criteria or fresh_q.description != q.description:
        raise ValueError("Question text changed after forecasting")
    if api.has_own_forecast(fresh):
        return {"status": "skipped-remote-existing", "question_id": q.id}
    comment = explanation(db, result, selected)
    with db.conn:
        db.conn.execute(
            "INSERT INTO tournament_submissions VALUES (?,?,?,?,?,?)",
            (q.id, entry["id"], "forecast_pending", utc(), comment, ""),
        )
    try:
        api.submit(q.id, entry["probability"])
    except Exception as exc:
        with db.conn:
            db.conn.execute(
                "UPDATE tournament_submissions SET status=?,error=?,updated_at=? WHERE question_id=?",
                ("forecast_unknown", type(exc).__name__, utc(), q.id),
            )
        raise RuntimeError(
            "Submission result uncertain; inspect remote account and journal before any retry"
        ) from exc
    with db.conn:
        db.conn.execute(
            "UPDATE tournament_submissions SET status=?,updated_at=? WHERE question_id=?",
            ("comment_pending", utc(), q.id),
        )
    try:
        api.comment(q.post_id, comment)
    except Exception as exc:
        with db.conn:
            db.conn.execute(
                "UPDATE tournament_submissions SET status=?,error=?,updated_at=? WHERE question_id=?",
                ("comment_unknown", type(exc).__name__, utc(), q.id),
            )
        raise RuntimeError(
            "Forecast accepted; comment status uncertain. No automatic resubmission."
        ) from exc
    with db.conn:
        db.conn.execute(
            "UPDATE tournament_submissions SET status=?,updated_at=? WHERE question_id=?",
            ("complete", utc(), q.id),
        )
    return {
        "status": "submitted",
        "question_id": q.id,
        "probability": entry["probability"],
    }


def forecast_post(db, api, post, config, submit=False):
    q = api.check_open(post)
    if api.has_own_forecast(post):
        return {"status": "skipped-remote-existing", "question_id": q.id}
    if db.rows("SELECT 1 FROM tournament_submissions WHERE question_id=?", (q.id,)):
        return {"status": "skipped-journal-existing", "question_id": q.id}
    with db.conn:
        db.question(q)
    if config["mode"] == "ai":
        _, errors = run_panel(db, q, config)
    else:
        errors = []
    result = forecast_existing(db, q.id, utc(), config)
    status = submit_result(db, api, q, result, config, submit)
    return {**status, "panel_errors": errors, "forecast": result}
