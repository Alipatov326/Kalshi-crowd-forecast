import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class WeightConfig:
    epsilon: float = 0.02
    alpha: float = 1.0
    prior_brier: float = 0.25
    prior_strength: float = 20
    min_history: int = 20
    min_forecasters: int = 3
    max_weight: float | None = None
    half_life_days: float | None = None
    rolling_days: float | None = None
    category_specific: bool = False
    horizon_specific: bool = False
    transformation: str = "inverse"
    matched_history: bool = False

    def __post_init__(self):
        for x in (self.epsilon, self.alpha, self.prior_brier, self.prior_strength):
            if not math.isfinite(x):
                raise ValueError("Non-finite weighting parameter")
        if (
            self.epsilon <= 0
            or self.alpha < 0
            or not 0 <= self.prior_brier <= 1
            or self.prior_strength <= 0
        ):
            raise ValueError("Invalid weighting parameters")
        if self.min_history < 0 or self.min_forecasters < 1:
            raise ValueError("Invalid minimum count")
        if self.max_weight is not None and not 0 < self.max_weight <= 1:
            raise ValueError("Invalid cap")
        for x in (self.half_life_days, self.rolling_days):
            if x is not None and (not math.isfinite(x) or x <= 0):
                raise ValueError("Invalid history window")
        if self.transformation not in ("inverse", "exponential"):
            raise ValueError("Unknown transformation")


def shrink(bs, n, cfg):
    return (
        n * (bs if n else cfg.prior_brier) + cfg.prior_strength * cfg.prior_brier
    ) / (n + cfg.prior_strength)


def normalize(scores, cap=None):
    a = np.asarray(scores, dtype=float)
    if a.size == 0 or np.any(~np.isfinite(a)) or np.any(a <= 0):
        raise ValueError("Positive finite scores required")
    if cap is not None and cap * len(a) < 1 - 1e-12:
        raise ValueError("Weight cap infeasible for available panel")
    w = a / a.sum()
    if cap is None:
        return w
    free = np.ones(len(a), dtype=bool)
    w = np.zeros(len(a))
    while free.any():
        candidate = a[free] / a[free].sum() * (1 - w[~free].sum())
        over = candidate > cap + 1e-12
        indices = np.where(free)[0]
        if not over.any():
            w[free] = candidate
            break
        w[indices[over]] = cap
        free[indices[over]] = False
    return w


def weights(stats, cfg, model="C"):
    keys = sorted(stats)
    if len(keys) < cfg.min_forecasters:
        raise ValueError("Insufficient available forecasters")
    losses = []
    for k in keys:
        s = stats[k]
        bs = s["brier"] if s["n"] else cfg.prior_brier
        if model == "B":
            bs = bs if s["n"] >= cfg.min_history else cfg.prior_brier
        elif model == "C":
            bs = shrink(bs, s.get("effective_n", s["n"]), cfg)
        elif model != "A":
            raise ValueError("Unknown aggregate model")
        losses.append(bs)
    # Log-space avoids overflow with tiny epsilon / large alpha.
    log_s = -cfg.alpha * (
        np.log(np.asarray(losses) + cfg.epsilon)
        if cfg.transformation == "inverse"
        else np.asarray(losses)
    )
    s = (
        np.ones(len(keys))
        if model == "A"
        else np.exp(np.maximum(log_s - log_s.max(), -700))
    )
    w = normalize(s, None if model == "A" else cfg.max_weight)
    return dict(zip(keys, w.tolist()))
