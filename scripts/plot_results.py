"""Render the README figure from reference metrics. Requires matplotlib."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

folder = Path(__file__).resolve().parents[1] / "reports" / "reference"
paired = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))["paired"]
plt.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "crowd-forecast"})
fig, ax = plt.subplots(figsize=(10, 3.1))
fig.subplots_adjust(left=0.235, right=0.95, top=0.74, bottom=0.29)
fig.text(
    0.045,
    0.86,
    "Change in Brier score versus equal weights",
    weight="bold",
    size=16,
    color="#182d43",
)
fig.text(
    0.045,
    0.765,
    "240 simulated events  ·  Mean difference and paired 95% bootstrap interval",
    size=10,
    color="#455f73",
)
ax.axvline(0, color="#67778c", linestyle="--", linewidth=1.3)
for y, key, color in [(1, "B-A", "#1761a2"), (0, "C-A", "#007863")]:
    entry = paired[key]
    low, high = entry["ci95"]
    ax.hlines(y, low, high, lw=3, color=color)
    ax.vlines([low, high], y - 0.08, y + 0.08, lw=2, color=color)
    ax.scatter(
        entry["mean_difference"], y, color=color, s=85, edgecolor="white", zorder=3
    )
ax.set_yticks([1, 0], ["Inverse Brier", "Regularized Brier"])
ax.set_ylim(-0.52, 1.52)
ax.set_xlim(-0.0014, 0.0004)
ax.set_xticks([-0.0012, -0.0008, -0.0004, 0, 0.0004])
ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:+.4f}" if x else "0"))
ax.tick_params(length=0, pad=8, labelsize=10, colors="#203950")
ax.grid(axis="x", color="#e3e9ef", linewidth=0.85)
ax.set_axisbelow(True)
ax.spines[:].set_visible(False)
fig.text(0.235, 0.072, "Lower error with weighting", size=10, color="#175881")
fig.text(
    0.95, 0.072, "Higher error with weighting", size=10, color="#5e6670", ha="right"
)
fig.savefig(folder / "paired-brier.svg", metadata={"Date": None})

svg = folder / "paired-brier.svg"
lines = svg.read_text(encoding="utf-8").splitlines()
svg.write_text("\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8")
