import os
from copy import deepcopy
from pathlib import Path

import yaml

from .signed import SignedConfig
from .weighting import WeightConfig


def load_config(path="config.yaml"):
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass
    c = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    WeightConfig(**c["weighting"])
    SignedConfig(**c.get("signed", {}))
    if c["metaculus"]["submission_model"] not in ("A", "B", "C", "F"):
        raise ValueError("Invalid submission model")
    if c["mode"] not in ("ai", "human", "synthetic"):
        raise ValueError("Invalid mode")
    if os.environ.get("LLM_MODEL"):
        c["llm"]["model"] = os.environ["LLM_MODEL"]
    return c


def demo_config(c):
    c = deepcopy(c)
    c.update(database="data/demo.sqlite", mode="synthetic")
    return c
