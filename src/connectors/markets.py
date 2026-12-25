"""Optional read-only quotes. Matching is strict and requires explicit event specifications."""

import json
from urllib.parse import quote

from ..models import digest, dt, probability, utc
from .http import HttpClient


def number(x):
    return None if x is None or x == "" else float(x)


def market_snapshot(platform, market_id, transport=None):
    if platform == "kalshi":
        h = HttpClient(
            "https://external-api.kalshi.com/trade-api/v2/", transport=transport
        )
        try:
            raw = h.request("GET", "markets/" + quote(str(market_id), safe=""))[
                "market"
            ]
        finally:
            h.close()
        bid = number(raw.get("yes_bid_dollars"))
        ask = number(raw.get("yes_ask_dollars"))
        p = (
            (bid + ask) / 2
            if bid is not None and ask is not None and 0 < bid <= ask < 1
            else None
        )
        title = raw.get("title")
        criteria = (
            (raw.get("rules_primary") or "") + "\n" + (raw.get("rules_secondary") or "")
        )
        volume = raw.get("volume_fp")
        timestamp = raw.get("updated_time")
        end = raw.get("close_time")
    elif platform == "polymarket":
        h = HttpClient("https://gamma-api.polymarket.com/", transport=transport)
        try:
            raw = h.request("GET", "markets/" + quote(str(market_id), safe=""))
        finally:
            h.close()

        def arr(k):
            return json.loads(raw[k]) if isinstance(raw.get(k), str) else raw.get(k, [])

        outcomes = arr("outcomes")
        prices = arr("outcomePrices")
        labels = [str(x).lower() for x in outcomes]
        if set(labels) != {"yes", "no"} or len(labels) != 2:
            raise ValueError("Only explicit Yes/No market outcomes supported")
        p = number(prices[labels.index("yes")]) if len(prices) == 2 else None
        # Gamma bestBid/bestAsk refer to its first outcome; invert if first is NO.
        bid = number(raw.get("bestBid"))
        ask = number(raw.get("bestAsk"))
        if labels[0] == "no":
            bid, ask = (
                (1 - ask if ask is not None else None),
                (1 - bid if bid is not None else None),
            )
        title = raw.get("question")
        criteria = raw.get("description") or ""
        volume = raw.get("volume")
        timestamp = raw.get("updatedAt")
        end = raw.get("endDate")
    else:
        raise ValueError("Unknown market platform")
    if p is not None:
        p = probability(p)
    return {
        "platform": platform,
        "market_id": str(market_id),
        "title": title,
        "criteria": criteria,
        "probability": p,
        "bid": bid,
        "ask": ask,
        "volume": volume,
        "source_timestamp": timestamp,
        "retrieved_at": utc(),
        "event_end": end,
        "criteria_hash": digest(criteria),
        "raw": raw,
        "quote_note": "Indicative probability, not an executable guaranteed price.",
    }


def verify_match(question, snapshot, match, max_age_seconds=600):
    """Reject title-only similarity and stale or changed settlement definitions.

    Semantic specs must be generated/validated upstream; this function does not
    claim to infer equivalence from prose. Never use ad-hoc human mappings in live competitions.
    """
    required = (
        "event",
        "deadline",
        "threshold",
        "operator",
        "unit",
        "settlement_source",
        "timezone",
        "void_rule",
    )
    left = match.get("question_spec", {})
    right = match.get("market_spec", {})
    if any(k not in left or k not in right for k in required):
        return False
    if any(left[k] != right[k] for k in required):
        return False
    if (
        match.get("question_id") != question.id
        or str(match.get("market_id")) != snapshot["market_id"]
    ):
        return False
    if match.get("platform") != snapshot["platform"]:
        return False
    if (
        match.get("question_criteria_hash") != digest(question.criteria)
        or match.get("market_criteria_hash") != snapshot["criteria_hash"]
    ):
        return False
    if float(match.get("confidence", 0)) < 0.99:
        return False
    if not snapshot.get("source_timestamp"):
        return False
    age = (dt(utc()) - dt(snapshot["source_timestamp"])).total_seconds()
    return 0 <= age <= max_age_seconds and snapshot["probability"] is not None
