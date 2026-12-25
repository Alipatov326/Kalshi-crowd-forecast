"""Wire formats checked against the official no-framework template, 2026-11-24."""

import os

from ..models import Question, dt, utc
from .http import HttpClient


class Metaculus:
    def __init__(self, config, transport=None):
        token = os.environ.get("METACULUS_TOKEN")
        if not token:
            raise ValueError("Set METACULUS_TOKEN for your bot account")
        self.http = HttpClient(
            "https://www.metaculus.com/api/",
            {"Authorization": f"Token {token}"},
            config["timeout_seconds"],
            config["request_interval_seconds"],
            transport,
        )

    def post(self, post_id):
        return self.http.request("GET", f"posts/{int(post_id)}/")

    def posts(self, tournament, limit=None):
        offset = 0
        all_posts = []
        while True:
            data = self.http.request(
                "GET",
                "posts/",
                params={
                    "tournaments": tournament,
                    "statuses": "open",
                    "forecast_type": "binary",
                    "include_description": "true",
                    "limit": 100,
                    "offset": offset,
                    "order_by": "-hotness",
                },
            )
            batch = data.get("results", []) if isinstance(data, dict) else data
            if not isinstance(batch, list):
                raise ValueError("Unexpected posts response")
            all_posts.extend(batch)
            if limit and len(all_posts) >= limit:
                return all_posts[:limit]
            if not batch or (isinstance(data, dict) and not data.get("next")):
                break
            if len(batch) < 100 and not (isinstance(data, dict) and data.get("next")):
                break
            offset += len(batch)
            if offset > 10000:
                raise RuntimeError("Pagination safety limit")
        return all_posts

    @staticmethod
    def parse_post(post):
        # Single binary questions only; groups and conditionals explicitly skipped.
        q = post.get("question")
        if not q or q.get("type") != "binary":
            return None
        close = q.get("scheduled_close_time")
        resolve = q.get("scheduled_resolve_time")
        if not close or not resolve:
            return None
        return Question(
            str(q["id"]),
            q.get("title") or post.get("title") or "",
            close,
            resolve,
            category="general",
            source="metaculus",
            post_id=int(post["id"]),
            description=q.get("description") or "",
            criteria=(q.get("resolution_criteria") or "")
            + "\n"
            + (q.get("fine_print") or ""),
            status=q.get("status") or "unknown",
        )

    @staticmethod
    def has_own_forecast(post):
        mine = (post.get("question") or {}).get("my_forecasts")
        if isinstance(mine, dict):
            return bool(mine.get("latest") or mine.get("history"))
        return bool(mine)

    def check_open(self, post, now=None):
        q = self.parse_post(post)
        raw = post.get("question") or {}
        now = utc(now)
        if not q or q.status != "open" or dt(now) >= dt(q.close_time):
            raise ValueError("Unsupported or closed question")
        if raw.get("open_time") and dt(now) < dt(raw["open_time"]):
            raise ValueError("Question not open yet")
        if raw.get("actual_close_time") and dt(now) >= dt(raw["actual_close_time"]):
            raise ValueError("Question closed early")
        if raw.get("resolution") is not None:
            raise ValueError("Question already resolved")
        if not q.description.strip() or not q.criteria.strip():
            raise ValueError("Question text unavailable; no invented criteria")
        return q

    def submit(self, qid, p):
        return self.http.request(
            "POST",
            "questions/forecast/",
            json=[
                {
                    "question": int(qid),
                    "source": "api",
                    "probability_yes": p,
                    "probability_yes_per_category": None,
                    "continuous_cdf": None,
                }
            ],
        )

    def comment(self, post_id, text):
        return self.http.request(
            "POST",
            "comments/create/",
            json={
                "text": text,
                "parent": None,
                "included_forecast": True,
                "is_private": True,
                "on_post": int(post_id),
            },
        )

    def update_resolutions(self, db):
        updated = 0
        unavailable = 0
        for q in db.rows("SELECT * FROM questions WHERE source='metaculus'"):
            post = self.post(q["post_id"])
            raw = post.get("question") or {}
            value = raw.get("resolution")
            if value in ("yes", "Yes", "1", 1):
                outcome = 1
            elif value in ("no", "No", "0", 0):
                outcome = 0
            else:
                unavailable += 1
                continue
            # Observation time is deliberately conservative; never backdate availability.
            with db.conn:
                db.resolve(q["id"], outcome, utc(), "metaculus-api-observed")
            updated += 1
        return {"resolved_observed": updated, "unavailable_or_nonbinary": unavailable}
