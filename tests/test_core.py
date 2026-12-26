import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from src.aggregation import aggregate, current_panel, history_stats, snapshots
from src.config import load_config
from src.database import Database
from src.demo import create_demo
from src.evaluation.backtest import paired_interval, run_backtest
from src.io import export_data, import_data
from src.models import Forecast, Question, utc
from src.scoring import brier, metrics
from src.weighting import WeightConfig, normalize, shrink, weights


class MathTests(unittest.TestCase):
    def test_known_brier(self):
        self.assertAlmostEqual(brier(0.8, 1), 0.04)
        self.assertAlmostEqual(brier(0.8, 0), 0.64)
        self.assertAlmostEqual(metrics([0.8, 0.2], [1, 0])["brier"], 0.04)

    def test_probability_validation(self):
        for p in [-0.01, 1.01, float("nan"), float("inf")]:
            with self.assertRaises(ValueError):
                brier(p, 1)
        with self.assertRaises(ValueError):
            brier(0.5, 2)

    def test_normalization(self):
        np.testing.assert_allclose(normalize([1, 2, 3]), [1 / 6, 2 / 6, 3 / 6])

    def test_weight_cap(self):
        w = normalize([100, 1, 1], 0.4)
        self.assertAlmostEqual(sum(w), 1)
        self.assertLessEqual(max(w), 0.4)
        with self.assertRaises(ValueError):
            normalize([1, 2], 0.4)

    def test_shrink(self):
        c = WeightConfig()
        self.assertAlmostEqual(shrink(0.1, 20, c), 0.175)
        self.assertEqual(shrink(0, 0, c), 0.25)

    def test_exact_aggregates(self):
        c = WeightConfig(min_history=0)
        panel = {"a": 0.2, "b": 0.5, "c": 0.8}
        stats = {k: {"n": 100, "brier": b} for k, b in zip(panel, [0.1, 0.2, 0.3])}
        out = aggregate(panel, stats, c)
        self.assertAlmostEqual(out["A"]["probability"], 0.5)
        expected = np.average([0.2, 0.5, 0.8], weights=[1 / 0.12, 1 / 0.22, 1 / 0.32])
        self.assertAlmostEqual(out["B"]["probability"], expected)

    def test_zero_brier_and_new_forecasters(self):
        c = WeightConfig()
        s = {
            "a": {"n": 20, "brier": 0},
            "b": {"n": 0, "brier": 0.25},
            "c": {"n": 1, "brier": 0},
        }
        for m in "ABC":
            w = weights(s, c, m)
            self.assertAlmostEqual(sum(w.values()), 1)
            self.assertTrue(all(np.isfinite(list(w.values()))))
        self.assertEqual(weights(s, c, "B")["b"], weights(s, c, "B")["c"])

    def test_missing_panel(self):
        s = {k: {"n": 0, "brier": 0.25} for k in "abc"}
        out = aggregate(dict(zip("abc", [0.1, 0.2, 0.3])), s, WeightConfig())
        self.assertEqual(set(out["C"]["weights"]), set("abc"))
        with self.assertRaises(ValueError):
            weights(dict(list(s.items())[:2]), WeightConfig())

    def test_log_loss_and_skill(self):
        m = metrics([0.5, 0.5], [0, 1])
        self.assertAlmostEqual(m["log_loss"], np.log(2))
        self.assertEqual(m["brier_skill"], 0)
        self.assertTrue(np.isfinite(metrics([0, 1], [1, 0])["log_loss"]))

    def test_exponential(self):
        s = {k: {"n": 20, "brier": v} for k, v in zip("abc", [0, 0.2, 0.8])}
        w = weights(s, WeightConfig(transformation="exponential"), "B")
        self.assertGreater(w["a"], w["c"])

    def test_bootstrap(self):
        x = paired_interval([-0.1] * 10, samples=100)
        np.testing.assert_allclose(x["ci95"], [-0.1, -0.1])
        x = paired_interval([-0.1] * 10, clusters=["a"] * 5 + ["b"] * 5, samples=100)
        self.assertEqual(x["method"], "cluster")

    def test_config_rejects_invalid(self):
        for kw in [
            {"epsilon": 0},
            {"alpha": -1},
            {"prior_strength": 0},
            {"max_weight": 1.5},
            {"half_life_days": 0},
        ]:
            with self.assertRaises(ValueError):
                WeightConfig(**kw)


class DatabaseTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Database(str(Path(self.tmp.name) / "t.sqlite"))
        self.c = load_config()
        self.c["mode"] = "synthetic"
        self.c["evaluation"]["bootstrap_samples"] = 50
        self.q = Question("q", "Test", "2025-01-02T00:00:00Z", "2025-01-04T00:00:00Z")
        self.db.question(self.q)
        self.db.conn.commit()

    def tearDown(self):
        self.db.close()
        self.tmp.cleanup()

    def add(self, agent="a", time="2025-01-01T00:00:00Z", p=0.8, version="1", qid="q"):
        f = Forecast(agent, version, qid, time, p, "synthetic")
        self.db.forecast(f)
        self.db.conn.commit()
        return f

    def test_duplicate_idempotent_and_conflict(self):
        f = self.add()
        self.assertFalse(self.db.forecast(f))
        with self.assertRaises(ValueError):
            self.db.forecast(replace(f, probability=0.2))

    def test_timestamp_timezone(self):
        self.assertEqual(utc("2025-01-01T02:00:00+02:00"), utc("2025-01-01T00:00:00Z"))
        with self.assertRaises(ValueError):
            utc("2025-01-01T00:00:00")

    def test_late_forecast(self):
        with self.assertRaises(ValueError):
            self.add(time=self.q.close_time)

    def test_repeated_updates_one_observation(self):
        self.add()
        self.add(time="2025-01-01T12:00:00Z", p=0.6)
        self.db.resolve("q", 1, "2025-01-04T00:00:00Z", "test")
        self.db.conn.commit()
        f, r = self.db.frames("synthetic")
        s = history_stats(
            f, r, ["a@1"], "2025-01-05T00:00:00Z", WeightConfig(), self.c["evaluation"]
        )
        self.assertEqual(s["a@1"]["n"], 1)
        self.assertAlmostEqual(s["a@1"]["brier"], 0.16)

    def test_no_future_outcome_leakage(self):
        self.add()
        self.db.resolve("q", 1, "2025-02-04T00:00:00Z", "test")
        self.db.conn.commit()
        f, r = self.db.frames("synthetic")
        for time in ("2025-01-05T00:00:00Z", "2025-02-04T00:00:00Z"):
            s = history_stats(f, r, ["a@1"], time, WeightConfig(), self.c["evaluation"])
            self.assertEqual(s["a@1"]["n"], 0)

    def test_unresolved_excluded(self):
        self.add()
        f, r = self.db.frames("synthetic")
        s = history_stats(
            f, r, ["a@1"], "2025-01-05T00:00:00Z", WeightConfig(), self.c["evaluation"]
        )
        self.assertEqual(s["a@1"]["n"], 0)

    def test_resolution_revision_asof(self):
        self.add()
        self.db.resolve("q", 1, "2025-01-04T00:00:00Z", "test")
        self.db.resolve("q", 0, "2025-01-10T00:00:00Z", "revision")
        self.db.conn.commit()
        f, r = self.db.frames("synthetic")
        s = history_stats(
            f, r, ["a@1"], "2025-01-06T00:00:00Z", WeightConfig(), self.c["evaluation"]
        )
        self.assertAlmostEqual(s["a@1"]["brier"], 0.04)
        s = history_stats(
            f, r, ["a@1"], "2025-01-11T00:00:00Z", WeightConfig(), self.c["evaluation"]
        )
        self.assertAlmostEqual(s["a@1"]["brier"], 0.64)

    def test_mode_segregation(self):
        self.add()
        self.assertTrue(self.db.frames("ai")[0].empty)

    def test_config_change_requires_version(self):
        f = self.add()
        with self.assertRaises(ValueError):
            self.db.forecast(replace(f, config={"new": "method"}))

    def test_versions_not_double_counted(self):
        self.add()
        self.add(time="2025-01-01T12:00:00Z", version="2", p=0.2)
        f, _ = self.db.frames("synthetic")
        p = current_panel(f, "q", "2025-01-01T13:00:00Z")
        self.assertEqual(p, {"a@2": 0.2})
        self.assertEqual(len(snapshots(f, self.c["evaluation"])), 1)

    def test_budget_atomic_and_unknown_retained(self):
        r = self.db.reserve_cost("p", "m", "q", 0.5, 0.75)
        with self.assertRaises(RuntimeError):
            self.db.reserve_cost("p", "m", "q", 0.5, 0.75)
        self.db.finish_cost(r, None, "failed", {})
        with self.assertRaises(RuntimeError):
            self.db.reserve_cost("p", "m", "q", 0.5, 0.75)
        self.db.finish_cost(r, 0.1, "complete", {})
        self.db.reserve_cost("p", "m", "q", 0.5, 0.75)

    def test_import_export_roundtrip(self):
        self.add()
        self.db.resolve("q", 1, "2025-01-04T00:00:00Z", "synthetic")
        self.db.conn.commit()
        for ext in ("csv", "json"):
            file = Path(self.tmp.name) / ("f." + ext)
            export_data(self.db, file, "synthetic")
            target = Database(str(Path(self.tmp.name) / (ext + ".sqlite")))
            try:
                self.assertEqual(import_data(target, file), 1)
                self.assertEqual(import_data(target, file), 0)
            finally:
                target.close()

    def test_rolling_and_decay(self):
        self.add()
        self.db.resolve("q", 1, "2025-01-04T00:00:00Z", "test")
        self.db.conn.commit()
        f, r = self.db.frames("synthetic")
        s = history_stats(
            f,
            r,
            ["a@1"],
            "2025-02-04T00:00:00Z",
            WeightConfig(rolling_days=7),
            self.c["evaluation"],
        )
        self.assertEqual(s["a@1"]["n"], 0)
        s = history_stats(
            f,
            r,
            ["a@1"],
            "2025-01-05T00:00:00Z",
            WeightConfig(half_life_days=1),
            self.c["evaluation"],
        )
        self.assertAlmostEqual(s["a@1"]["effective_n"], 0.5)

    def test_demo_walk_forward_future_invariance(self):
        self.c["signed"].update(min_fit=4, min_validation=4)
        create_demo(self.db, n=45)
        _, t, _ = run_backtest(
            self.db, self.c, as_of="2025-03-20T00:00:00Z", save=False
        )
        create_demo(self.db, n=65)
        _, t2, _ = run_backtest(
            self.db, self.c, as_of="2025-03-20T00:00:00Z", save=False
        )
        common = t2.set_index("question_id").loc[t.question_id]
        np.testing.assert_allclose(
            t[["A", "B", "C", "F"]], common[["A", "B", "C", "F"]]
        )
        self.assertTrue(t.cutoff.is_monotonic_increasing)
        self.assertEqual(len(t), t.question_id.nunique())
        self.assertTrue(t.iloc[0]["selected_agent"] is None)

    def test_matched_history(self):
        for agent in "ab":
            self.add(agent=agent)
        self.db.resolve("q", 1, "2025-01-04T00:00:00Z", "test")
        self.db.conn.commit()
        f, r = self.db.frames("synthetic")
        s = history_stats(
            f,
            r,
            ["a@1", "b@1", "c@1"],
            "2025-01-05T00:00:00Z",
            WeightConfig(matched_history=True),
            self.c["evaluation"],
        )
        self.assertTrue(all(x["n"] == 0 for x in s.values()))


if __name__ == "__main__":
    unittest.main()
