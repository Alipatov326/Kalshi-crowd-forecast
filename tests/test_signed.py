import json
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import numpy as np

from main import parser
from src.competition import predict
from src.evaluation.contrarian import simulate
from src.signed import SignedConfig, pool, select
from src.weighting import WeightConfig


def request(n=160):
    start = datetime(2025, 1, 1, tzinfo=UTC)
    history = []
    for i in range(n):
        t = start + timedelta(days=i)
        history.append(
            {
                "id": str(i),
                "as_of": t.isoformat(),
                "known_at": (t + timedelta(hours=2)).isoformat(),
                "panel": {
                    "counter@1": 0.99 if i % 2 == 0 else 0.01,
                    "a@1": 0.5,
                    "b@1": 0.5,
                },
                "outcome": i % 2,
            }
        )
    return {
        "id": "test",
        "as_of": (start + timedelta(days=n)).isoformat(),
        "panel": {"counter@1": 0.99, "a@1": 0.5, "b@1": 0.5},
        "history": history,
    }


class SignedTests(unittest.TestCase):
    def test_end_to_end_reversal_and_reconstruction(self):
        req = request()
        result = predict(req)
        self.assertEqual(result["diagnostics"]["route"], "signed")
        self.assertLess(result["coefficients"]["counter@1"], 0)
        self.assertLess(result["probability"], 0.1)
        coeff = result["coefficients"]
        x = np.array([[req["panel"][k] for k in coeff]])
        beta = np.array([result["diagnostics"]["intercept"], *coeff.values()])
        self.assertAlmostEqual(pool(x, beta)[0], result["probability"])

    def test_version_reset_and_missing_history(self):
        req = request()
        req["panel"]["counter@2"] = req["panel"].pop("counter@1")
        info = predict(req)["diagnostics"]
        self.assertEqual(info["matched"], 0)
        self.assertEqual(info["route"], "C")
        req = request(120)
        del req["history"][0]["panel"]["b@1"]
        self.assertEqual(predict(req)["diagnostics"]["matched"], 119)

    def test_late_outcomes_and_target_guard(self):
        req = request(121)
        req["history"][0]["known_at"] = req["as_of"]
        req["history"][1]["known_at"] = "2028-01-01T00:00:00Z"
        self.assertEqual(predict(req)["diagnostics"]["matched"], 119)
        req["history"][2]["id"] = req["id"]
        with self.assertRaises(ValueError):
            predict(req)

    def test_fit_purges_outcomes_known_at_validation_boundary(self):
        x, y = simulate("reversed", 2, 120)
        t = np.arange(120)
        known = t + 0.2
        known[1] = 80
        info, _ = select(x, y, t, known, WeightConfig())
        self.assertEqual(info["n_fit"], 79)
        self.assertEqual(info["route"], "C")

    def test_validation_never_used_to_fit(self):
        x, y = simulate("reversed", 3, 200)
        t = np.arange(200)
        info, models = select(x, y, t, t + 0.2, WeightConfig())
        self.assertEqual(info["route"], "signed")
        y[-60:] = 1 - y[-60:]
        changed, new = select(x, y, t, t + 0.2, WeightConfig())
        self.assertNotEqual(changed["route"], "signed")
        np.testing.assert_allclose(models["signed"], new["signed"])

    def test_no_gain_from_reversing_constant_noise(self):
        x = np.tile([0.0, 0.5, 1.0], (160, 1))
        y = np.arange(160) % 2
        t = np.arange(160)
        info, _ = select(x, y, t, t + 0.1, WeightConfig())
        self.assertEqual(info["route"], "C")

    def test_optimizer_failure_falls_back(self):
        with patch("src.signed.fit", return_value=None):
            info = predict(request())["diagnostics"]
        self.assertEqual(info["reason"], "fit failed")
        self.assertEqual(info["route"], "C")

    def test_example_and_default_dry_run(self):
        example = json.loads(Path("examples/competition.json").read_text())
        self.assertAlmostEqual(predict(example)["probability"], 0.3267898538924979)
        args = parser().parse_args(["tournament", "--model", "F"])
        self.assertFalse(args.submit)

    def test_bad_config(self):
        for kw in (
            {"ridge": 0},
            {"min_validation": 0},
            {"min_fit": 0.5},
            {"margin": float("nan")},
        ):
            with self.assertRaises(ValueError):
                SignedConfig(**kw)
