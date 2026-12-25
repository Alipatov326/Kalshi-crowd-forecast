import csv
import json
from pathlib import Path

from .models import Forecast, Question

COLUMNS = [
    "question_id",
    "title",
    "close_time",
    "resolve_time",
    "category",
    "source",
    "cluster",
    "forecaster_id",
    "version",
    "timestamp",
    "probability",
    "mode",
    "reasoning",
    "sources",
    "model",
    "provider",
    "cost_usd",
    "outcome",
    "known_at",
    "config",
]


def import_data(db, path):
    path = Path(path)
    with path.open(encoding="utf-8-sig", newline="") as fh:
        rows = (
            json.load(fh)
            if path.suffix.lower() == ".json"
            else list(csv.DictReader(fh))
        )
    count = 0
    # Atomic import: conflicting duplicates or invalid rows roll back the entire file.
    with db.conn:
        for row in rows:
            q = Question(
                id=str(row["question_id"]),
                title=row["title"],
                close_time=row["close_time"],
                resolve_time=row["resolve_time"],
                category=row.get("category") or "general",
                source=row.get("source") or row["mode"],
                cluster=row.get("cluster") or "",
                description=row.get("description") or "",
                criteria=row.get("criteria") or "",
                post_id=int(row["post_id"]) if row.get("post_id") else None,
            )
            db.question(q)

            def obj(k, default):
                v = row.get(k)
                return json.loads(v) if isinstance(v, str) and v else (v or default)

            f = Forecast(
                forecaster_id=row["forecaster_id"],
                version=str(row["version"]),
                question_id=q.id,
                timestamp=row["timestamp"],
                probability=row["probability"],
                mode=row["mode"],
                reasoning=row.get("reasoning") or "",
                sources=obj("sources", []),
                model=row.get("model") or "none",
                provider=row.get("provider") or "none",
                cost_usd=float(row.get("cost_usd") or 0),
                config=obj("config", {}),
            )
            count += db.forecast(f)
        # Resolve after all forecasts are ingested, then reject retrospective rows.
        for row in rows:
            if row.get("outcome") not in ("", None):
                y = float(row["outcome"])
                if y not in (0, 1):
                    raise ValueError("Invalid binary outcome")
                if not row.get("known_at"):
                    raise ValueError("Resolution availability timestamp required")
                db.resolve(
                    str(row["question_id"]),
                    int(y),
                    row["known_at"],
                    row.get("source") or row["mode"],
                )
        bad = db.rows(
            "SELECT f.id FROM forecasts f JOIN resolutions r ON f.question_id=r.question_id WHERE f.timestamp>=r.known_at LIMIT 1"
        )
        if bad:
            raise ValueError("Forecasts after outcome availability are prohibited")
    return count


def export_data(db, path, mode):
    rows = db.rows(
        """SELECT f.*,v.forecaster_id,v.version,v.config_json,q.title,q.close_time,q.resolve_time,q.category,q.source,q.cluster,q.description,q.criteria,q.post_id
    FROM forecasts f JOIN forecaster_versions v ON v.key=f.forecaster_key JOIN questions q ON q.id=f.question_id WHERE f.mode=? ORDER BY f.timestamp""",
        (mode,),
    )
    res = {
        r["question_id"]: r
        for r in db.rows("SELECT * FROM resolutions ORDER BY known_at")
    }
    out = []
    for r in rows:
        d = {k: r.get(k, "") for k in COLUMNS}
        rr = res.get(r["question_id"], {})
        d.update(
            sources=r["sources_json"],
            config=r["config_json"],
            outcome=rr.get("outcome", ""),
            known_at=rr.get("known_at", ""),
            description=r["description"],
            criteria=r["criteria"],
            post_id=r["post_id"],
        )
        out.append(d)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".json":
        path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    else:
        with path.open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(
                fh, fieldnames=COLUMNS + ["description", "criteria", "post_id"]
            )
            w.writeheader()
            w.writerows(out)
    return len(out)
