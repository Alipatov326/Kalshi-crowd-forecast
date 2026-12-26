"""Offline, one JSON request per process. No credentials, provider calls or orders."""

import json
import sys
from dataclasses import asdict
from datetime import timedelta

from .aggregation import forecast_existing
from .database import Database
from .models import Forecast, Question, dt, utc
from .weighting import WeightConfig


def predict(request):
    """Consume one timestamped panel per event and only outcomes known before now."""
    now = utc(request["as_of"])
    target = str(request["id"])
    seen = {target}
    config = {
        "mode": "ai",
        "weighting": asdict(WeightConfig()),
        "evaluation": {"cutoff_lead_hours": 0, "max_staleness_hours": 168},
    }
    db = Database(":memory:")

    def add(qid, at, panel):
        # These are snapshot times, not the closing time of the external market.
        # The shared replay engine uses strict timestamps before a cutoff.
        end = utc(dt(at) + timedelta(microseconds=1))
        db.question(Question(qid, qid, end, end, source="competition"))
        identities = set()
        for key, p in panel.items():
            identity, sep, version = key.partition("@")
            if not sep or "@" in version or identity in identities:
                raise ValueError("Use a single versioned id@version per identity")
            identities.add(identity)
            db.forecast(Forecast(identity, version, qid, at, p, "ai"))

    try:
        with db.conn:
            for row in request.get("history", []):
                qid = str(row["id"])
                if qid in seen:
                    raise ValueError("Duplicate event or target in history")
                seen.add(qid)
                known = utc(row["known_at"])
                if known >= now:
                    continue
                at = utc(row["as_of"])
                if at >= known:
                    raise ValueError("History forecast must precede outcome")
                add(qid, at, row["panel"])
                db.resolve(qid, row["outcome"], known, "competition")
            add(target, now, request["panel"])
        result = forecast_existing(db, target, now, config)
        f = result["aggregates"]["F"]
        return {
            "id": target,
            "probability": f["probability"],
            "coefficients": f["weights"],
            "diagnostics": f["diagnostics"],
        }
    finally:
        db.close()


if __name__ == "__main__":
    print(json.dumps(predict(json.load(sys.stdin)), allow_nan=False))
