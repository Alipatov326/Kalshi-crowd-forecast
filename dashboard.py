"""Read-only dashboard. Sliders affect research previews, never live config."""

from copy import deepcopy
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.aggregation import aggregate, current_panel, history_stats
from src.config import load_config
from src.database import Database
from src.evaluation.backtest import run_backtest
from src.models import dt, utc
from src.weighting import WeightConfig

st.set_page_config(page_title="Crowd Forecast", page_icon="◈", layout="wide")
st.title("Crowd Forecast")
st.caption(
    "Brier-weighted forecasting research · binary events · local scores, not official competition scores"
)
c = load_config()
demo = Path("data/demo.sqlite").exists()
mode = st.sidebar.selectbox(
    "Data provenance", ["synthetic", "ai", "human"], index=0 if demo else 1
)
path = st.sidebar.text_input(
    "Database", "data/demo.sqlite" if mode == "synthetic" else c["database"]
)
st.sidebar.caption(
    "Experimental controls below do not change config.yaml or submit forecasts."
)
c = deepcopy(c)
c["mode"] = mode
c["database"] = path
c["weighting"]["alpha"] = st.sidebar.slider(
    "Alpha", 0.0, 3.0, float(c["weighting"]["alpha"]), 0.1
)
c["weighting"]["epsilon"] = st.sidebar.slider(
    "Epsilon", 0.001, 0.1, float(c["weighting"]["epsilon"]), 0.001
)
c["weighting"]["prior_strength"] = st.sidebar.slider(
    "Prior strength", 1, 100, int(c["weighting"]["prior_strength"])
)
if mode == "synthetic":
    st.warning(
        "SYNTHETIC DEMONSTRATION. These are simulated events and agents, not competition results."
    )
else:
    st.info(
        f"Provenance filter: {mode.upper()}. Independent calls can still have correlated errors."
    )
if not Path(path).exists():
    st.info("Run python main.py demo, or initialize and populate your live database.")
    st.stop()
db = Database(path)
try:
    f, r = db.frames(mode)
    if f.empty:
        st.info("No forecasts in this mode yet.")
        st.stop()
    report, t, ind = run_backtest(db, c, save=False)
    tabs = st.tabs(
        [
            "Performance",
            "Questions & weights",
            "History & provenance",
            "Submissions & costs",
        ]
    )
    with tabs[0]:
        cols = st.columns(5)
        for col, m in zip(cols[:4], ["A", "B", "C", "F"]):
            value = report["metrics"].get(m, {}).get("brier")
            col.metric(
                {
                    "A": "Equal-weight Brier",
                    "B": "Inverse-Brier Brier",
                    "C": "Regularized Brier",
                    "F": "Adaptive Brier",
                }[m],
                f"{value:.4f}" if value is not None else "—",
            )
        cols[4].metric("Forecast coverage", f"{report['coverage']:.1%}")
        st.caption(report["coverage_denominator"])
        if not t.empty:
            category = st.selectbox(
                "Category", ["All"] + sorted(t.category.unique().tolist())
            )
            horizon = st.selectbox(
                "Horizon", ["All"] + sorted(t.horizon.unique().tolist())
            )
            view = t.copy()
            if category != "All":
                view = view[view.category == category]
            if horizon != "All":
                view = view[view.horizon == horizon]
            st.caption(
                "Top metrics and paired intervals cover all events; charts below follow the filters."
            )
            cumulative = pd.DataFrame({"cutoff": view.cutoff})
            for m in ("A", "B", "C", "F"):
                cumulative[m] = ((view[m] - view.outcome) ** 2).expanding().mean()
            st.plotly_chart(
                px.line(
                    cumulative,
                    x="cutoff",
                    y=["A", "B", "C", "F"],
                    title="Cumulative mean Brier score",
                ),
                width="stretch",
            )
            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=[0, 1],
                    y=[0, 1],
                    name="Ideal",
                    mode="lines",
                    line={"dash": "dash"},
                )
            )
            from src.scoring import metrics

            for m in ("A", "B", "C", "F"):
                cal = metrics(view[m], view.outcome).get("calibration", [])
                fig.add_trace(
                    go.Scatter(
                        x=[x["predicted"] for x in cal],
                        y=[x["observed"] for x in cal],
                        mode="lines+markers",
                        name=m,
                        text=[f"n={x['n']}" for x in cal],
                    )
                )
            fig.update_layout(
                title="Calibration",
                xaxis_title="Forecast probability",
                yaxis_title="Observed YES frequency",
            )
            st.plotly_chart(fig, width="stretch")
            st.write("Paired Brier differences: negative favors the weighted model.")
            st.json(report["paired"])
            if not ind.empty:
                errors = ind[ind.question_id.isin(view.question_id)].pivot(
                    index="question_id", columns="agent", values="error"
                )
                st.plotly_chart(
                    px.imshow(
                        errors.corr(min_periods=3),
                        zmin=-1,
                        zmax=1,
                        color_continuous_scale="RdBu",
                        title="Forecast error correlation",
                    ),
                    width="stretch",
                )
            st.dataframe(
                pd.DataFrame(report["individual"]).T.drop(
                    columns=["calibration"], errors="ignore"
                ),
                width="stretch",
            )
            st.write("Individual agents on the full matched-question intersection")
            st.dataframe(
                pd.DataFrame(report["matched_individual"]).T.drop(
                    columns=["calibration"], errors="ignore"
                ),
                width="stretch",
            )
        else:
            st.info("No eligible resolved events yet.")
    with tabs[1]:
        qs = db.rows("SELECT * FROM questions ORDER BY close_time DESC")
        qs = [q for q in qs if q["id"] in set(f.question_id)]
        selected = st.selectbox("Question", [q["id"] for q in qs])
        q = next(q for q in qs if q["id"] == selected)
        st.subheader(q["title"])
        st.caption(
            f"Status: {q['status']} · source: {q['source']} · close: {q['close_time']}"
        )
        event = t[t.question_id == selected] if not t.empty else t
        as_of = event.iloc[0].cutoff if not event.empty else utc()
        panel = current_panel(
            f, selected, as_of, c["evaluation"]["max_staleness_hours"]
        )
        cfg = WeightConfig(**c["weighting"])
        stats, hist = history_stats(
            f,
            r,
            panel,
            as_of,
            cfg,
            c["evaluation"],
            selected,
            q["category"],
            (dt(q["resolve_time"]) - dt(as_of)).total_seconds() / 3600,
            return_history=True,
        )
        if len(panel) >= cfg.min_forecasters:
            out = aggregate(panel, stats, cfg, hist, c)
            st.json(out["F"]["diagnostics"])
            st.caption(
                "Historical replay at " + as_of if not event.empty else "Current panel"
            )
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "agent": k,
                            "probability": p,
                            **stats[k],
                            "weight_B": out["B"]["weights"][k],
                            "weight_C": out["C"]["weights"][k],
                            "coefficient_F": out["F"]["weights"][k],
                        }
                        for k, p in panel.items()
                    ]
                ),
                width="stretch",
            )
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "model": m,
                            "probability": v["probability"],
                            "difference_from_equal": v["probability"]
                            - out["A"]["probability"],
                            "concentration": v["concentration"],
                        }
                        for m, v in out.items()
                    ]
                ),
                width="stretch",
            )
        else:
            st.info("Fewer than the minimum eligible forecasters.")
        st.dataframe(r[r.question_id == selected], width="stretch")
    with tabs[2]:
        st.dataframe(f.sort_values("timestamp", ascending=False), width="stretch")
        st.dataframe(r, width="stretch")
        st.download_button(
            "Download forecast view",
            f.to_csv(index=False),
            "forecast_view.csv",
            "text/csv",
        )
    with tabs[3]:
        st.dataframe(db.rows("SELECT * FROM tournament_submissions"), width="stretch")
        usage = db.rows("SELECT * FROM api_usage ORDER BY timestamp DESC")
        st.metric(
            "Accounted API cost (USD)",
            f"{sum(x['actual_usd'] if x['actual_usd'] is not None else x['reserved_usd'] for x in usage):.2f}",
        )
        st.caption(
            "Unknown or failed call costs retain their reserved amount. Provider billing is authoritative."
        )
        st.dataframe(usage, width="stretch")
finally:
    db.close()
