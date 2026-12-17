"""Streamlit dashboard (Option B): three tabs.

1. Price history with model forecast overlays - pick model, date range.
2. Negative-price probability calendar - heatmap of predicted probability by
   day x hour, with realised negative hours marked.
3. Model error table - MAE/RMSE overall, on negative hours, and by forecast step.

Run:  streamlit run code/dashboard.py
Everything is read from data/ and output/, so it works with partial results too.
"""
from __future__ import annotations

import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "output"

st.set_page_config(page_title="DE-LU day-ahead prices", layout="wide")


@st.cache_data(show_spinner=False)
def load_price() -> pd.DataFrame:
    p = pd.read_parquet(DATA / "price.parquet")
    if isinstance(p, pd.Series):
        p = p.to_frame("price")
    if len(p.columns) == 1:
        p.columns = ["price"]
    return p.sort_index()


def _to_local(df: pd.DataFrame, cols=("origin", "target")) -> pd.DataFrame:
    """CSV round-trips tz-aware timestamps as strings; rebuild them in local time."""
    for c in cols:
        if c in df.columns:
            df[c] = (pd.to_datetime(df[c], utc=True, errors="coerce")
                     .dt.tz_convert("Europe/Berlin"))
    return df


@st.cache_data(show_spinner=False)
def load_predictions() -> dict[str, pd.DataFrame]:
    out = {}
    for f in sorted(OUT.glob("predictions_*.csv")):
        d = _to_local(pd.read_csv(f))
        out[f.stem.replace("predictions_", "")] = d
    return out


@st.cache_data(show_spinner=False)
def load_summary() -> pd.DataFrame:
    p = OUT / "model_summary.csv"
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_neg() -> pd.DataFrame:
    p = OUT / "neg_oof.csv"
    if not p.exists():
        return pd.DataFrame()
    d = _to_local(pd.read_csv(p))
    d["p_cal"] = d["p_cal"].clip(0, 1)
    return d


def tab_price(preds: dict[str, pd.DataFrame]) -> None:
    st.subheader("Price history and model forecast")
    price = load_price()
    c1, c2, c3 = st.columns([1, 2, 1])
    with c1:
        model = st.selectbox("model", list(preds) or ["(no predictions yet)"])
    with c2:
        default_start = price.index.max() - pd.Timedelta(days=21)
        rng = st.date_input("date range", (default_start.date(),
                                          price.index.max().date()),
                            min_value=price.index.min().date(),
                            max_value=price.index.max().date())
    with c3:
        show_price_only = st.checkbox("hide actual price", value=False)

    if not preds:
        st.info("run `python code/train.py --models lgbm` to produce predictions")
        return
    pred = preds[model]
    start = pd.Timestamp(rng[0], tz="Europe/Berlin")
    end = (pd.Timestamp(rng[1], tz="Europe/Berlin") + pd.Timedelta(days=1)
           if len(rng) > 1 else price.index.max())
    w = price.loc[(price.index >= start) & (price.index < end)]
    pv = pred[(pred["target"] >= start) & (pred["target"] < end)]
    long = pd.concat([
        w.reset_index().rename(columns={"index": "time"})
         .assign(series="actual")[["time", "price", "series"]],
        pv[["target", "y_pred"]].rename(columns={"target": "time"})
          .assign(series="forecast", price=lambda d: d["y_pred"])
          [["time", "price", "series"]],
    ])
    if not show_price_only:
        chart = alt.Chart(long).mark_line(strokeWidth=1.2).encode(
            x=alt.X("time:T", title=None), y=alt.Y("price:Q", title="EUR/MWh"),
            color=alt.Color("series:N", scale=alt.Scale(
                domain=["actual", "forecast"], range=["#2c3e50", "#c0392b"])))
        st.altair_chart(chart.properties(height=380).interactive(), use_container_width=True)
    else:
        st.altair_chart(alt.Chart(pv).mark_line().encode(
            x="target:T", y="y_pred:Q"), use_container_width=True)

    err = (pv["y_pred"] - pv["y"]).dropna()
    k1, k2, k3 = st.columns(3)
    k1.metric("MAE (window)", f"{err.abs().mean():.1f} EUR/MWh")
    k2.metric("RMSE (window)", f"{(err ** 2).mean() ** 0.5:.1f}")
    k3.metric("bias (pred-actual)", f"{err.mean():+.1f}")


def tab_neg() -> None:
    st.subheader("Negative-price probability calendar")
    d = load_neg()
    if d.empty:
        st.info("run `python code/neg_price.py` to build the probability calendar")
        return
    c1, c2 = st.columns([1, 1])
    with c1:
        thr = st.slider("flag threshold", 0.05, 0.95, 0.30, 0.05)
    with c2:
        months = sorted(d["target"].dt.to_period("M").astype(str).unique())
        pick = st.multiselect("months", months, default=months[-4:])

    sub = d[d["target"].dt.to_period("M").astype(str).isin(pick)].copy()
    sub["date"] = sub["target"].dt.normalize()
    sub["pct"] = (sub["p_cal"] * 100).round(1)
    heat = alt.Chart(sub).mark_rect().encode(
        x=alt.X("hour:O", title="hour of day"),
        y=alt.Y("date:T", title=None, timeUnit="yearmonthdate"),
        color=alt.Color("pct:Q", title="P(price < 0) %",
                        scale=alt.Scale(scheme="reds", domain=[0, max(20, sub["pct"].max())])),
        tooltip=["date:T", "hour:O", alt.Tooltip("pct:Q", title="P(neg) %"),
                 alt.Tooltip("y:Q", title="actual EUR/MWh")])
    flagged = alt.Chart(sub[sub["p_cal"] >= thr]).mark_point(
        color="#111", size=8, filled=False).encode(x="hour:O", y="date:T")
    st.altair_chart((heat + flagged).properties(height=420), use_container_width=True)
    st.caption(f"circles = hours above the {thr:.2f} threshold")

    hits = sub[sub["p_cal"] >= thr]
    k1, k2, k3 = st.columns(3)
    k1.metric("hours flagged", len(hits))
    if len(hits):
        k2.metric("precision", f"{(hits['y_neg'] == 1).mean():.0%}")
        k3.metric("recall",
                  f"{(hits['y_neg'].sum() / max(1, sub['y_neg'].sum())):.0%}")


def tab_models() -> None:
    st.subheader("Model accuracy")
    s = load_summary()
    if s.empty:
        st.info("run `python code/train.py` to produce model_summary.csv")
        return
    show = [c for c in ["model", "n", "MAE", "RMSE", "bias", "MAE_neg_hours",
                        "MAE_pos_hours", "n_neg_hours", "fit_predict_s"]
            if c in s.columns]
    st.dataframe(s[show].round(2), use_container_width=True, hide_index=True)

    steps = []
    for f in sorted(OUT.glob("metrics_by_step_*.csv")):
        d = pd.read_csv(f)
        d["model"] = f.stem.replace("metrics_by_step_", "")
        steps.append(d)
    if steps:
        d = pd.concat(steps)
        chart = alt.Chart(d).mark_line(point=True).encode(
            x=alt.X("step:Q", title="forecast step (h ahead of origin)"),
            y=alt.Y("MAE:Q", title="MAE (EUR/MWh)"),
            color="model:N", tooltip=["model", "step", "MAE", "RMSE"])
        st.altair_chart(chart.properties(height=330).interactive(),
                        use_container_width=True)

    neg = OUT / "neg_metrics_pooled.csv"
    if neg.exists():
        st.markdown("**Negative-price classifier (out-of-fold 2024-2026)**")
        st.dataframe(pd.read_csv(neg).round(4), hide_index=True)
    for img, cap in [("neg_calibration.png", "calibration"),
                     ("neg_pr_curve.png", "precision-recall")]:
        if (OUT / img).exists():
            st.image(str(OUT / img), caption=cap, width=420)


def main() -> None:
    price = load_price()
    st.title("DE-LU day-ahead electricity prices")
    st.caption(f"data: {price.index.min():%Y-%m-%d} to {price.index.max():%Y-%m-%d}, "
               f"{len(price):,} hourly observations | "
               f"negatives: {(price['price'] < 0).mean():.2%}")
    preds = load_predictions()
    t1, t2, t3 = st.tabs(["Price and forecasts", "Negative-price probability",
                          "Model accuracy"])
    with t1:
        tab_price(preds)
    with t2:
        tab_neg()
    with t3:
        tab_models()


main()
