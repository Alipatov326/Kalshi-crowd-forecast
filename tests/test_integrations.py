import json
import os
import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import Mock, patch

import httpx

from src.config import load_config
from src.connectors.http import HttpClient
from src.connectors.markets import market_snapshot, verify_match
from src.connectors.metaculus import Metaculus
from src.database import Database
from src.forecasters.panel import run_panel
from src.models import utc
from src.tournament.runner import submit_result


def example_post():
    now = datetime.now(UTC)
    return {
        "id": 12,
        "title": "Example",
        "question": {
            "id": 34,
            "type": "binary",
            "title": "Example",
            "status": "open",
            "open_time": (now - timedelta(hours=1)).isoformat(),
            "scheduled_close_time": (now + timedelta(hours=2)).isoformat(),
            "scheduled_resolve_time": (now + timedelta(days=3)).isoformat(),
            "description": "A test event",
            "resolution_criteria": "YES if event occurs.",
            "my_forecasts": None,
            "resolution": None,
        },
    }


class ApiTests(unittest.TestCase):
    def test_get_retry_and_auth_failure(self):
        responses = [httpx.Response(503), httpx.Response(200, json={"ok": 1})]
        h = HttpClient(
            "https://example.test",
            transport=httpx.MockTransport(lambda r: responses.pop(0)),
        )
        with patch("src.connectors.http.time.sleep"):
            self.assertEqual(h.request("GET", "x"), {"ok": 1})
        h.close()
        h = HttpClient(
            "https://example.test",
            transport=httpx.MockTransport(
                lambda r: httpx.Response(403, json={"error": "access"})
            ),
        )
        with self.assertRaises(httpx.HTTPStatusError):
            h.request("GET", "x")
        h.close()

    def test_no_content_success(self):
        h = HttpClient(
            "https://example.test",
            transport=httpx.MockTransport(lambda _: httpx.Response(204)),
        )
        self.assertIsNone(h.request("POST", "x"))
        h.close()

    def test_post_never_retried(self):
        count = []
        h = HttpClient(
            "https://example.test",
            transport=httpx.MockTransport(
                lambda r: count.append(1) or httpx.Response(503)
            ),
        )
        with self.assertRaises(httpx.HTTPStatusError):
            h.request("POST", "x", json={})
        self.assertEqual(len(count), 1)
        h.close()

    def test_metaculus_wire_format(self):
        seen = []
        post = example_post()

        def handler(req):
            seen.append(req)
            if req.method == "POST":
                return httpx.Response(200, json={})
            return httpx.Response(200, json={"results": [post], "next": None})

        c = load_config()["metaculus"]
        c["request_interval_seconds"] = 0
        with patch.dict(os.environ, {"METACULUS_TOKEN": "fake"}):
            api = Metaculus(c, httpx.MockTransport(handler))
        self.assertEqual(len(api.posts("minibench")), 1)
        api.submit(34, 0.3)
        api.comment(12, "hello")
        self.assertEqual(seen[0].headers["Authorization"], "Token fake")
        self.assertEqual(json.loads(seen[1].content)[0]["question"], 34)
        self.assertTrue(json.loads(seen[2].content)["is_private"])
        api.http.close()

    def test_hidden_fields_and_unsupported_types(self):
        p = example_post()
        p["question"]["description"] = None
        api = object.__new__(Metaculus)
        with self.assertRaises(ValueError):
            api.check_open(p)
        p["question"]["type"] = "numeric"
        self.assertIsNone(api.parse_post(p))

    def test_market_outcome_orientation(self):
        raw = {
            "id": "x",
            "question": "test",
            "description": "rules",
            "outcomes": '["No","Yes"]',
            "outcomePrices": '["0.7","0.3"]',
            "bestBid": 0.68,
            "bestAsk": 0.72,
        }
        s = market_snapshot(
            "polymarket",
            "x",
            httpx.MockTransport(lambda r: httpx.Response(200, json=raw)),
        )
        self.assertAlmostEqual(s["probability"], 0.3)
        self.assertAlmostEqual(s["bid"], 0.28)
        self.assertAlmostEqual(s["ask"], 0.32)

    def test_title_only_match_rejected(self):
        self.assertFalse(
            verify_match(
                Metaculus.parse_post(example_post()),
                {"market_id": "x"},
                {"confidence": 1},
            )
        )


class SubmissionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Database(str(Path(self.tmp.name) / "t.sqlite"))
        self.c = load_config()
        self.post = example_post()
        self.q = Metaculus.parse_post(self.post)
        self.db.question(self.q)
        self.db.conn.commit()
        self.api = Mock()
        self.api.post.return_value = self.post
        self.api.parse_post.return_value = self.q
        self.api.has_own_forecast.return_value = False
        self.result = {
            "question_id": "34",
            "as_of": utc(),
            "panel": {},
            "stats": {},
            "aggregates": {"C": {"id": "a", "probability": 0.4, "weights": {}}},
        }

    def tearDown(self):
        self.db.close()
        self.tmp.cleanup()

    def test_dry_run_no_writes(self):
        r = submit_result(self.db, self.api, self.q, self.result, self.c)
        self.assertEqual(r["status"], "dry-run")
        self.api.submit.assert_not_called()
        self.api.comment.assert_not_called()
        self.assertEqual(self.db.rows("SELECT * FROM tournament_submissions"), [])

    def test_signed_dry_run(self):
        self.c["metaculus"]["submission_model"] = "F"
        self.result["aggregates"]["F"] = {
            **self.result["aggregates"]["C"],
            "diagnostics": {
                "route": "signed",
                "scale": "logit",
                "intercept": 0.2,
                "matched": 120,
                "n_fit": 80,
                "n_validation": 40,
                "reason": "test",
            },
        }
        dry = submit_result(self.db, self.api, self.q, self.result, self.c)
        self.assertIn("intercept 0.2000", dry["explanation"])
        self.api.submit.assert_not_called()
        self.assertEqual(
            submit_result(self.db, self.api, self.q, self.result, self.c, True)[
                "status"
            ],
            "submitted",
        )

    def test_live_and_duplicate(self):
        r = submit_result(self.db, self.api, self.q, self.result, self.c, True)
        self.assertEqual(r["status"], "submitted")
        r = submit_result(self.db, self.api, self.q, self.result, self.c, True)
        self.assertEqual(r["status"], "blocked-existing-journal")
        self.api.submit.assert_called_once()
        self.api.comment.assert_called_once()

    def test_remote_duplicate(self):
        self.api.has_own_forecast.return_value = True
        r = submit_result(self.db, self.api, self.q, self.result, self.c, True)
        self.assertEqual(r["status"], "skipped-remote-existing")
        self.api.submit.assert_not_called()

    def test_submission_timeout_blocks_retry(self):
        self.api.submit.side_effect = TimeoutError()
        with self.assertRaises(RuntimeError):
            submit_result(self.db, self.api, self.q, self.result, self.c, True)
        self.assertEqual(
            self.db.rows("SELECT status FROM tournament_submissions")[0]["status"],
            "forecast_unknown",
        )
        submit_result(self.db, self.api, self.q, self.result, self.c, True)
        self.api.submit.assert_called_once()

    def test_comment_failure_does_not_resubmit_forecast(self):
        self.api.comment.side_effect = TimeoutError()
        with self.assertRaises(RuntimeError):
            submit_result(self.db, self.api, self.q, self.result, self.c, True)
        self.assertEqual(
            self.db.rows("SELECT status FROM tournament_submissions")[0]["status"],
            "comment_unknown",
        )
        submit_result(self.db, self.api, self.q, self.result, self.c, True)
        self.api.submit.assert_called_once()

    def test_synthetic_submission_blocked(self):
        self.c["mode"] = "synthetic"
        with self.assertRaises(ValueError):
            submit_result(self.db, self.api, self.q, self.result, self.c, True)
        self.api.submit.assert_not_called()

    def test_mock_panel_isolation_and_identity(self):
        self.c["llm"]["model"] = "test-model"
        payloads = []

        def request(method, path, **kwargs):
            payloads.append(kwargs["json"])
            return {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "probability": 0.42,
                                    "reasoning": "base rate",
                                    "sources": [],
                                }
                            )
                        }
                    }
                ],
                "usage": {"cost": 0.01},
            }

        with (
            patch.dict(os.environ, {"OPENROUTER_API_KEY": "fake"}),
            patch("src.forecasters.panel.HttpClient") as factory,
        ):
            factory.return_value.request.side_effect = request
            forecasts, errors = run_panel(self.db, self.q, self.c)
            self.assertEqual(len(forecasts), 5)
            self.assertEqual(len(errors), 1)
            self.assertEqual(len(payloads), 5)
            for x in payloads:
                text = x["messages"][1]["content"]
                self.assertNotIn("0.42", text)
                self.assertNotIn(
                    "base rate", text.lower().split("question and evidence:")[-1]
                )
            forecasts2, _ = run_panel(self.db, self.q, self.c)
            self.assertEqual(forecasts2, [])
            self.c["llm"]["model"] = "different-model"
            forecasts3, _ = run_panel(self.db, self.q, self.c)
            self.assertEqual(len(forecasts3), 5)
            self.assertNotEqual(forecasts[0].version, forecasts3[0].version)
            self.c["llm"]["daily_budget_usd"] = 20
            self.c["agents"][0]["model"] = "override"
            forecasts4, _ = run_panel(self.db, self.q, self.c)
            self.assertEqual(len(forecasts4), 1)
            self.assertEqual(payloads[-1]["model"], "override")
            self.assertNotEqual(forecasts3[0].version, forecasts4[0].version)


if __name__ == "__main__":
    unittest.main()
