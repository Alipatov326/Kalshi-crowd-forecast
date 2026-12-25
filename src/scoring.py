import numpy as np

from .models import probability


def brier(p, y):
    p = probability(p)
    if y not in (0, 1):
        raise ValueError("Binary outcome required")
    return (p - y) ** 2


def metrics(p, y, reference=None, bins=10):
    p, y = np.asarray(p, float), np.asarray(y, float)
    if len(p) == 0:
        return {}
    if (
        np.any(~np.isfinite(p))
        or np.any((p < 0) | (p > 1))
        or np.any(~np.isin(y, [0, 1]))
    ):
        raise ValueError("Invalid evaluation data")
    bs = float(np.mean((p - y) ** 2))
    ref = np.full(len(p), 0.5) if reference is None else np.asarray(reference, float)
    ref_bs = float(np.mean((ref - y) ** 2))
    z = np.clip(p, 1e-12, 1 - 1e-12)
    cells = []
    for j in range(bins):
        mask = np.minimum((p * bins).astype(int), bins - 1) == j
        if mask.any():
            cells.append(
                {
                    "bin": j,
                    "n": int(mask.sum()),
                    "predicted": float(p[mask].mean()),
                    "observed": float(y[mask].mean()),
                }
            )
    return {
        "n": len(p),
        "brier": bs,
        "log_loss": float(-np.mean(y * np.log(z) + (1 - y) * np.log(1 - z))),
        "brier_skill": 1 - bs / ref_bs if ref_bs else None,
        "accuracy": float(np.mean((p >= 0.5) == y)),
        "ece": sum(x["n"] * abs(x["predicted"] - x["observed"]) for x in cells)
        / len(p),
        "calibration": cells,
    }
