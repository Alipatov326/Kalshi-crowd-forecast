"""Chronologically gated logistic stacking for binary forecasts."""

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit

from .weighting import weights


@dataclass(frozen=True)
class SignedConfig:
    min_fit: int = 80
    min_validation: int = 40
    ridge: float = 10.0
    margin: float = 0.002

    def __post_init__(self):
        for n in (self.min_fit, self.min_validation):
            if type(n) is not int or n < 1:
                raise ValueError("Positive integer sample sizes required")
        if (
            not math.isfinite(self.ridge)
            or self.ridge <= 0
            or not math.isfinite(self.margin)
            or self.margin < 0
        ):
            raise ValueError("Invalid signed pool settings")


def design(panel):
    x = logit(np.clip(panel, 0.01, 0.99))
    return np.column_stack((np.ones(len(x)), x))


def fit(x, y, ridge, positive):
    # Penalize departures from equal log-odds pooling, including base-rate drift.
    k = x.shape[1] - 1
    prior = np.r_[0.0, np.full(k, 1 / k)]

    def objective(beta):
        z = x @ beta
        shift = beta - prior
        loss = np.sum(np.logaddexp(0.0, z) - y * z) + ridge * (shift @ shift) / 2
        return loss, x.T @ (expit(z) - y) + ridge * shift

    bounds = [(None, None)] + [(0, None)] * k if positive else None
    result = minimize(objective, prior, jac=True, method="L-BFGS-B", bounds=bounds)
    return result.x if result.success and np.isfinite(result.x).all() else None


def pool(x, beta):
    return np.clip(expit(design(x) @ beta), 0.005, 0.995)


def score(p, y):
    z = np.clip(p, 1e-12, 1 - 1e-12)
    return {
        "log_loss": float(-np.mean(y * np.log(z) + (1 - y) * np.log1p(-z))),
        "brier": float(np.mean((p - y) ** 2)),
    }


def c_weights(x, y, cfg, decay=None):
    losses = np.average((x - y[:, None]) ** 2, axis=0, weights=decay)
    n = len(y) if decay is None else float(decay.sum())
    stats = {
        i: {"n": len(y), "effective_n": n, "brier": b} for i, b in enumerate(losses)
    }
    return np.array(list(weights(stats, cfg, "C").values()))


def select(x, y, cutoff, known, cfg, settings=SignedConfig()):
    """Input is complete, already resolved history ordered by forecast cutoff.

    Times are in days. A resolution revised after the split is purged from fit.
    Keep validation forecasts out of the fitted coefficients even after selection.
    """
    info = {"route": "C", "matched": len(y), "reason": "insufficient history"}
    if len(y) < settings.min_fit + settings.min_validation:
        return info, {}
    split = cutoff[-max(settings.min_validation, len(y) * 3 // 10)]
    train = (cutoff < split) & (known < split)
    valid = cutoff >= split
    info.update(n_fit=int(train.sum()), n_validation=int(valid.sum()))
    if train.sum() < settings.min_fit:
        return info, {}
    a, b = x[train], y[train]
    decay = None
    if cfg.half_life_days:
        decay = np.exp2((known[train] - split) / cfg.half_life_days)
        if not decay.any():
            info["reason"] = "expired history"
            return info, {}
    v, t = x[valid], y[valid]
    scores = {
        "A": score(v.mean(axis=1), t),
        "C": score(v @ c_weights(a, b, cfg, decay), t),
    }
    models = {
        name: fit(design(a), b, settings.ridge, name == "positive")
        for name in ("positive", "signed")
    }
    if any(beta is None for beta in models.values()):
        info["reason"] = "fit failed"
        return info, {}
    scores.update({name: score(pool(v, beta), t) for name, beta in models.items()})
    info.update(validation=scores, reason="no validation gain")

    def beats(name, rivals):
        return all(
            scores[name]["log_loss"] + settings.margin < scores[r]["log_loss"]
            and scores[name]["brier"] <= scores[r]["brier"]
            for r in rivals
        )

    info["positive_passed"] = beats("positive", ("A", "C"))
    if np.any(models["signed"][1:] < 0) and beats("signed", ("A", "C", "positive")):
        info.update(route="signed", reason="inversion improved validation")
    elif info["positive_passed"]:
        info.update(route="positive", reason="calibration improved validation")
    return info, models


def signed_forecast(panel, history, fallback, cfg, settings, lead_hours):
    keys = sorted(panel)
    info = {"route": "C", "reason": "insufficient history", "matched": 0}
    if history.question_id.nunique() >= settings.min_fit + settings.min_validation:
        p = (
            history.pivot(
                index="question_id", columns="forecaster_key", values="probability"
            )
            .reindex(columns=keys)
            .dropna()
        )
        meta = (
            history.drop_duplicates("question_id")
            .set_index("question_id")
            .loc[p.index]
            .sort_values("close_time")
        )

        def days(s):
            return (
                pd.to_datetime(s, utc=True) - pd.Timestamp("1970-01-01", tz="UTC")
            ).dt.total_seconds().to_numpy() / 86400

        info, models = select(
            p.loc[meta.index].to_numpy(float),
            meta.outcome.to_numpy(float),
            days(meta.close_time) - lead_hours / 24,
            days(meta.known_at),
            cfg,
            settings,
        )
    else:
        info["matched"] = int(
            (history.groupby("question_id").size() == len(keys)).sum()
        )
    if info["route"] == "C":
        return {**fallback, "diagnostics": {**info, "scale": "probability"}}
    beta = models[info["route"]]
    x = np.array([[panel[k] for k in keys]])
    magnitude = np.abs(beta[1:])
    h = float(np.sum((magnitude / magnitude.sum()) ** 2)) if magnitude.any() else 0.0
    return {
        "probability": float(pool(x, beta)[0]),
        "weights": dict(zip(keys, beta[1:].tolist())),
        "concentration": h,
        "effective_panel_size": 1 / h if h else 0.0,
        "diagnostics": {**info, "scale": "logit", "intercept": float(beta[0])},
    }
