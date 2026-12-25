"""SQLite journal. UTC is normalized before comparison; source records are immutable."""

import json
import sqlite3
from dataclasses import asdict
from pathlib import Path

from .models import digest, dt, utc

SCHEMA = """
CREATE TABLE IF NOT EXISTS forecasters(id TEXT PRIMARY KEY);
CREATE TABLE IF NOT EXISTS forecaster_versions(key TEXT PRIMARY KEY, forecaster_id TEXT REFERENCES forecasters(id), version TEXT NOT NULL, config_json TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS questions(id TEXT PRIMARY KEY, title TEXT NOT NULL, close_time TEXT NOT NULL, resolve_time TEXT NOT NULL, category TEXT, source TEXT, post_id INTEGER, description TEXT, criteria TEXT, status TEXT, cluster TEXT);
CREATE TABLE IF NOT EXISTS forecasts(id TEXT PRIMARY KEY, forecaster_key TEXT REFERENCES forecaster_versions(key), question_id TEXT REFERENCES questions(id), timestamp TEXT NOT NULL, probability REAL CHECK(probability>=0 AND probability<=1), mode TEXT NOT NULL, reasoning TEXT, sources_json TEXT, model TEXT, provider TEXT, cost_usd REAL, horizon_hours REAL, UNIQUE(forecaster_key,question_id,timestamp,mode));
CREATE INDEX IF NOT EXISTS forecast_event_time ON forecasts(question_id,timestamp);
CREATE INDEX IF NOT EXISTS forecast_mode ON forecasts(mode);
CREATE TABLE IF NOT EXISTS resolutions(question_id TEXT REFERENCES questions(id), known_at TEXT NOT NULL, outcome INTEGER CHECK(outcome IN (0,1)), source TEXT NOT NULL, PRIMARY KEY(question_id,known_at));
CREATE INDEX IF NOT EXISTS resolution_time ON resolutions(known_at);
CREATE TABLE IF NOT EXISTS historical_scores(run_id TEXT, forecaster_key TEXT, as_of TEXT, stats_json TEXT, PRIMARY KEY(run_id,forecaster_key));
CREATE TABLE IF NOT EXISTS aggregate_forecasts(id TEXT PRIMARY KEY, question_id TEXT, as_of TEXT, model TEXT, probability REAL, mode TEXT, config_json TEXT, panel_json TEXT, software_version TEXT);
CREATE TABLE IF NOT EXISTS model_weights(aggregate_id TEXT REFERENCES aggregate_forecasts(id), forecaster_key TEXT, weight REAL, PRIMARY KEY(aggregate_id,forecaster_key));
CREATE TABLE IF NOT EXISTS tournament_submissions(question_id TEXT PRIMARY KEY, aggregate_id TEXT, status TEXT, updated_at TEXT, comment TEXT, error TEXT);
CREATE TABLE IF NOT EXISTS backtest_results(id TEXT PRIMARY KEY, created_at TEXT, mode TEXT, config_json TEXT, report_json TEXT);
CREATE TABLE IF NOT EXISTS api_usage(id TEXT PRIMARY KEY, timestamp TEXT, provider TEXT, model TEXT, question_id TEXT, reserved_usd REAL, actual_usd REAL, status TEXT, detail_json TEXT);
"""


class Database:
    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path, timeout=30)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys=ON")
        self.conn.execute("PRAGMA journal_mode=WAL")
        version = self.conn.execute("PRAGMA user_version").fetchone()[0]
        if version not in (0, 1):
            raise RuntimeError("Unsupported database schema version")
        self.conn.executescript(SCHEMA)
        self.conn.execute("PRAGMA user_version=1")
        self.conn.commit()

    def close(self):
        self.conn.close()

    def rows(self, sql, params=()):
        return [dict(x) for x in self.conn.execute(sql, params)]

    def question(self, q):
        q = asdict(q)
        old = self.rows("SELECT * FROM questions WHERE id=?", (q["id"],))
        if old:
            # A changed cutoff/definition would invalidate historical evaluation.
            for k in ("close_time", "resolve_time", "source", "criteria"):
                if old[0][k] != q[k]:
                    raise ValueError(
                        f"Question {q['id']}: changed {k}; version its ID explicitly"
                    )
            self.conn.execute(
                "UPDATE questions SET status=? WHERE id=?", (q["status"], q["id"])
            )
        else:
            self.conn.execute(
                "INSERT INTO questions VALUES (" + ",".join("?" * len(q)) + ")",
                tuple(q.values()),
            )

    def forecast(self, f):
        q = self.rows("SELECT * FROM questions WHERE id=?", (f.question_id,))
        if not q:
            raise ValueError("Unknown question")
        if dt(f.timestamp) >= dt(q[0]["close_time"]):
            raise ValueError("Forecast at or after close")
        if self.rows(
            "SELECT 1 FROM resolutions WHERE question_id=? AND known_at<=?",
            (f.question_id, f.timestamp),
        ):
            raise ValueError("Forecast made after outcome was available")
        config = json.dumps(f.config, sort_keys=True)
        self.conn.execute(
            "INSERT OR IGNORE INTO forecasters VALUES (?)", (f.forecaster_id,)
        )
        old = self.rows(
            "SELECT config_json FROM forecaster_versions WHERE key=?", (f.key,)
        )
        if old and old[0]["config_json"] != config:
            raise ValueError("Forecaster config changed without a new version")
        self.conn.execute(
            "INSERT OR IGNORE INTO forecaster_versions VALUES (?,?,?,?)",
            (f.key, f.forecaster_id, f.version, config),
        )
        rid = digest([f.key, f.question_id, f.timestamp, f.mode])
        values = (
            rid,
            f.key,
            f.question_id,
            f.timestamp,
            f.probability,
            f.mode,
            f.reasoning,
            json.dumps(f.sources),
            f.model,
            f.provider,
            f.cost_usd,
            (dt(q[0]["resolve_time"]) - dt(f.timestamp)).total_seconds() / 3600,
        )
        old = self.rows("SELECT * FROM forecasts WHERE id=?", (rid,))
        if old:
            if tuple(old[0].values()) != values:
                raise ValueError("Conflicting duplicate forecast")
            return False
        self.conn.execute(
            "INSERT INTO forecasts VALUES (" + ",".join("?" * len(values)) + ")", values
        )
        return True

    def resolve(self, qid, outcome, known_at, source):
        if outcome not in (0, 1):
            raise ValueError("Only binary resolutions supported")
        known_at = utc(known_at)
        old = self.rows(
            "SELECT * FROM resolutions WHERE question_id=? ORDER BY known_at DESC LIMIT 1",
            (str(qid),),
        )
        if old and old[0]["outcome"] == outcome:
            return
        if old and known_at <= old[0]["known_at"]:
            raise ValueError("Resolution revisions must advance known_at")
        self.conn.execute(
            "INSERT INTO resolutions VALUES (?,?,?,?)",
            (str(qid), known_at, outcome, source),
        )
        self.conn.execute(
            "UPDATE questions SET status='resolved' WHERE id=?", (str(qid),)
        )

    def frames(self, mode):
        import pandas as pd

        f = pd.read_sql_query(
            "SELECT f.*,q.category,q.close_time,q.resolve_time,q.cluster FROM forecasts f JOIN questions q ON q.id=f.question_id WHERE f.mode=?",
            self.conn,
            params=(mode,),
        )
        r = pd.read_sql_query("SELECT * FROM resolutions", self.conn)
        return f, r

    def save_aggregate(self, qid, as_of, model, p, mode, config, panel, w, stats):
        from . import __version__

        rid = digest([qid, as_of, model, mode, config, panel, __version__])
        self.conn.execute(
            "INSERT OR IGNORE INTO aggregate_forecasts VALUES (?,?,?,?,?,?,?,?,?)",
            (
                rid,
                qid,
                as_of,
                model,
                p,
                mode,
                json.dumps(config, sort_keys=True),
                json.dumps(panel, sort_keys=True),
                __version__,
            ),
        )
        for k, v in w.items():
            self.conn.execute(
                "INSERT OR IGNORE INTO model_weights VALUES (?,?,?)", (rid, k, v)
            )
            self.conn.execute(
                "INSERT OR IGNORE INTO historical_scores VALUES (?,?,?,?)",
                (rid, k, as_of, json.dumps(stats[k])),
            )
        self.conn.commit()
        return rid

    def reserve_cost(self, provider, model, qid, amount, budget):
        import uuid

        if amount <= 0 or budget <= 0:
            raise ValueError("Positive cost reservation and budget required")
        now = utc()
        rid = str(uuid.uuid4())
        with self.conn:
            self.conn.execute("BEGIN IMMEDIATE")
            spent = self.conn.execute(
                "SELECT COALESCE(SUM(COALESCE(actual_usd,reserved_usd)),0) FROM api_usage WHERE timestamp>=?",
                (now[:10],),
            ).fetchone()[0]
            if spent + amount > budget + 1e-12:
                raise RuntimeError("Daily API budget exhausted")
            self.conn.execute(
                "INSERT INTO api_usage VALUES (?,?,?,?,?,?,NULL,?,?)",
                (rid, now, provider, model, qid, amount, "reserved", "{}"),
            )
        return rid

    def finish_cost(self, rid, actual, status, detail):
        with self.conn:
            self.conn.execute(
                "UPDATE api_usage SET actual_usd=?,status=?,detail_json=? WHERE id=?",
                (actual, status, json.dumps(detail), rid),
            )
