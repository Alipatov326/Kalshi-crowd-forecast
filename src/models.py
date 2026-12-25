"""Validated UTC timestamps and immutable domain records."""

import hashlib
import json
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone


def utc(value=None):
    if value is None:
        return datetime.now(timezone.utc).isoformat(timespec="microseconds")
    d = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if d.tzinfo is None:
        raise ValueError("Timestamps must include a UTC offset")
    return d.astimezone(timezone.utc).isoformat(timespec="microseconds")


def dt(value):
    return datetime.fromisoformat(utc(value))


def probability(value):
    p = float(value)
    if not math.isfinite(p) or not 0 <= p <= 1:
        raise ValueError(f"Invalid probability: {value}")
    return p


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, default=str).encode()
    ).hexdigest()


@dataclass
class Question:
    id: str
    title: str
    close_time: str
    resolve_time: str
    category: str = "general"
    source: str = "synthetic"
    post_id: int | None = None
    description: str = ""
    criteria: str = ""
    status: str = "open"
    cluster: str = ""

    def __post_init__(self):
        self.id = str(self.id)
        self.close_time = utc(self.close_time)
        self.resolve_time = utc(self.resolve_time)


@dataclass
class Forecast:
    forecaster_id: str
    version: str
    question_id: str
    timestamp: str
    probability: float
    mode: str
    reasoning: str = ""
    sources: list = field(default_factory=list)
    model: str = "none"
    provider: str = "none"
    cost_usd: float = 0
    horizon_hours: float = 0
    config: dict = field(default_factory=dict)

    def __post_init__(self):
        self.question_id = str(self.question_id)
        self.timestamp = utc(self.timestamp)
        self.probability = probability(self.probability)
        if self.mode not in ("synthetic", "human", "ai"):
            raise ValueError("mode must be synthetic, human or ai")
        if not self.forecaster_id or not self.version:
            raise ValueError("Persistent forecaster ID and version required")
        if not math.isfinite(self.cost_usd) or self.cost_usd < 0:
            raise ValueError("Invalid cost")

    @property
    def key(self):
        return f"{self.forecaster_id}@{self.version}"
