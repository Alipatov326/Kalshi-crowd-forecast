"""CLI: all tournament runs default to dry-run; no implicit remote writes."""

import argparse
import json
import logging
import sys
from pathlib import Path

from src.aggregation import forecast_existing, history_stats
from src.config import demo_config, load_config
from src.database import Database
from src.evaluation.backtest import optimize, run_backtest, write_report
from src.io import export_data, import_data
from src.models import utc
from src.weighting import WeightConfig, weights


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--db")
    p.add_argument("--mode", choices=["ai", "human", "synthetic"])
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("init")
    sub.add_parser("demo")
    sub.add_parser("discover")
    for name in ("import-data", "export-data"):
        s = sub.add_parser(name)
        s.add_argument("--file", required=True)
    s = sub.add_parser("backtest")
    s.add_argument("--as-of")
    s.add_argument("--out", default="reports/generated")
    for name in ("scores", "weights"):
        s = sub.add_parser(name)
        s.add_argument("--as-of")
        s.add_argument("--question-id")
    s = sub.add_parser("optimize")
    s.add_argument("--validation-start", required=True)
    s.add_argument("--validation-end", required=True)
    s.add_argument("--out", default="reports/validation.json")
    s = sub.add_parser("forecast")
    s.add_argument(
        "--question-id",
        required=True,
        help="Local question ID, or Metaculus question ID together with --post-id",
    )
    s.add_argument("--post-id", type=int)
    s.add_argument("--dry-run", action="store_true", default=True)
    s = sub.add_parser("tournament")
    s.add_argument("--name", default="testing")
    s.add_argument(
        "--model",
        choices=["A", "B", "C", "F"],
        help="Override tournament aggregation model",
    )
    s.add_argument("--limit", type=int, default=3)
    g = s.add_mutually_exclusive_group()
    g.add_argument("--dry-run", action="store_true")
    g.add_argument("--submit", action="store_true")
    sub.add_parser("update-resolutions")
    s = sub.add_parser("market")
    s.add_argument("--platform", choices=["kalshi", "polymarket"], required=True)
    s.add_argument("--market-id", required=True)
    s.add_argument("--out", required=True)
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    c = load_config(args.config)
    if args.command == "tournament" and args.model:
        c["metaculus"]["submission_model"] = args.model
    if args.db:
        c["database"] = args.db
    if args.mode:
        c["mode"] = args.mode
    if args.command == "demo":
        c = demo_config(c)
    Path("logs").mkdir(exist_ok=True)
    logging.basicConfig(
        filename="logs/bot.log",
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    db = Database(c["database"])
    try:
        command = args.command
        if command == "init":
            out = {"database": c["database"], "schema_version": 1}
        elif command == "demo":
            from src.demo import create_demo

            create_demo(db)
            export_data(db, "data/synthetic_forecasts.csv", "synthetic")
            report, table, ind = run_backtest(db, c)
            write_report(report, table, ind, "reports/demo")
            out = {
                "mode": "SYNTHETIC ONLY",
                "database": c["database"],
                "metrics": report["metrics"],
                "paired": report["paired"],
                "dashboard": "python -m streamlit run dashboard.py",
            }
        elif command == "import-data":
            out = {"inserted": import_data(db, args.file)}
        elif command == "export-data":
            out = {"exported": export_data(db, args.file, c["mode"])}
        elif command == "backtest":
            report, table, ind = run_backtest(db, c, args.as_of)
            write_report(report, table, ind, args.out)
            out = report
        elif command == "optimize":
            out = optimize(db, c, args.validation_start, args.validation_end)
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
        elif command in ("scores", "weights"):
            f, r = db.frames(c["mode"])
            as_of = utc(args.as_of)
            cfg = WeightConfig(**c["weighting"])
            if args.question_id:
                result = forecast_existing(db, args.question_id, as_of, c)
                out = result["stats"] if command == "scores" else result["aggregates"]
            else:
                keys = sorted(f.forecaster_key.unique())
                stats = history_stats(f, r, keys, as_of, cfg, c["evaluation"])
                out = (
                    stats
                    if command == "scores"
                    else {
                        "hypothetical_all_versions": weights(stats, cfg),
                        "note": "For actual current-panel weights, specify --question-id.",
                    }
                )
        elif command == "market":
            from src.connectors.markets import market_snapshot

            out = market_snapshot(args.platform, args.market_id)
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
        elif command == "forecast" and not args.post_id:
            out = forecast_existing(db, args.question_id, utc(), c)
        else:
            from src.connectors.metaculus import Metaculus
            from src.tournament.runner import forecast_post

            api = Metaculus(c["metaculus"])
            try:
                if command == "update-resolutions":
                    out = api.update_resolutions(db)
                elif command == "discover":
                    out = []
                    for name, slug in c["metaculus"]["tournaments"].items():
                        posts = api.posts(slug)
                        out.append(
                            {
                                "name": name,
                                "slug": slug,
                                "open_binary_posts": len(posts),
                                "questions": [
                                    {
                                        "post_id": p["id"],
                                        "question_id": (p.get("question") or {}).get(
                                            "id"
                                        ),
                                        "title": p.get("title"),
                                    }
                                    for p in posts
                                ],
                            }
                        )
                elif command == "forecast":
                    post = api.post(args.post_id)
                    if str((post.get("question") or {}).get("id")) != args.question_id:
                        raise ValueError("post-id and question-id mismatch")
                    out = forecast_post(db, api, post, c, False)
                elif command == "tournament":
                    if args.limit < 1:
                        raise ValueError("limit must be positive")
                    slug = c["metaculus"]["tournaments"].get(args.name, args.name)
                    out = []
                    for post in api.posts(slug, limit=args.limit):
                        try:
                            out.append(forecast_post(db, api, post, c, args.submit))
                        except Exception as exc:  # noqa: BLE001 - isolate failures per question
                            out.append(
                                {
                                    "post_id": post.get("id"),
                                    "status": "error",
                                    "error": str(exc),
                                }
                            )
                    if not out:
                        out = {"status": "no-open-binary-questions", "tournament": slug}
                else:
                    raise ValueError("Unknown command")
            finally:
                api.http.close()
        print(json.dumps(out, indent=2, default=str))
        if isinstance(out, list) and any(x.get("status") == "error" for x in out):
            return 1
        return 0
    except Exception as exc:
        logging.getLogger(__name__).exception("Command failed: %s", args.command)
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    finally:
        db.close()


if __name__ == "__main__":
    sys.exit(main())
