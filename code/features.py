"""Feature construction for the day-ahead price task, shared by every model.

Information set (documented in the report): the DE day-ahead auction for delivery
day D clears at ~12:15 on D-1, so at an origin of 12:00 on D-1 the model knows
every published price up to and including day D-1 23:00. That is why target-relative
lags (t-24, t-48, t-168) are legitimate inputs for a day-ahead forecast, and why
"yesterday same hour" is a fair seasonal-naive baseline.

Builds one row per (origin, target hour):

    features  step, calendar, price lags (t-24/-48/-168), origin-window stats,
              day-ahead wind/solar forecast for the target hour
    y         realised price at the target hour

All lookups use `Series.asof`, which tolerates the 23/25-hour DST days instead of
assuming a fixed 24-hour offset.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
TZ = "Europe/Berlin"

EASTER = ["2020-04-12", "2021-04-04", "2022-04-17", "2023-04-09", "2024-03-31",
          "2025-04-20", "2026-04-05"]
FIXED = ["01-01", "05-01", "10-03", "12-25", "12-26"]


def _holidays() -> set[str]:
    hol = set()
    for y in range(2020, 2027):
        hol.update(f"{y}-{md}" for md in FIXED)
    for e in EASTER:
        t = pd.Timestamp(e)
        hol.add(f"{t:%Y-%m-%d}")
        hol.add(f"{(t - pd.Timedelta(days=2)):%Y-%m-%d}")    # Good Friday
        hol.add(f"{(t + pd.Timedelta(days=1)):%Y-%m-%d}")    # Easter Monday
        hol.add(f"{(t + pd.Timedelta(days=39)):%Y-%m-%d}")   # Ascension
        hol.add(f"{(t + pd.Timedelta(days=50)):%Y-%m-%d}")   # Whit Monday
    return hol


HOLIDAYS = _holidays()
RENEW_COLS = ["Solar", "Wind onshore", "Wind offshore", "Renewables total"]


def load_panel() -> pd.DataFrame:
    price = pd.read_parquet(DATA / "price.parquet")
    if isinstance(price, pd.Series):
        price = price.to_frame("price")
    if len(price.columns) == 1:
        price.columns = ["price"]
    df = price[["price"]].copy()
    p = DATA / "renewables_forecast.parquet"
    if p.exists():
        renew = pd.read_parquet(p)
        renew = renew[~renew.index.duplicated(keep="last")]
        keep = [c for c in RENEW_COLS if c in renew.columns]
        df = df.join(renew[keep], how="left")
    return df.sort_index()


def day_start(ts: pd.Timestamp) -> pd.Timestamp:
    return pd.Timestamp(ts.date(), tz=TZ)


def origin_grid(test_start: pd.Timestamp, test_end: pd.Timestamp) -> list[tuple]:
    """Daily origins at 12:00 local, each forecasting the following 24 hours."""
    out = []
    d = day_start(test_start)
    while d < test_end:
        origin = d - pd.Timedelta(hours=12)
        targets = [d + pd.Timedelta(hours=h) for h in range(24)]
        out.append((origin, targets))
        d += pd.Timedelta(days=1)
    return out


def _asof(s: pd.Series, ts: pd.Timestamp) -> float:
    try:
        v = s.asof(ts)
    except (KeyError, ValueError):
        return np.nan
    return float(v) if pd.notna(v) else np.nan


def feature_row(panel: pd.DataFrame, origin: pd.Timestamp, t: pd.Timestamp) -> dict:
    p = panel["price"]
    # Cut-off: the whole delivery day D-1 is already published (the auction for
    # D-1 cleared at 12:15 on D-2), so 23:00 on the origin's day is the last
    # known price. Built from a local wall-clock string so DST cannot shift it.
    cutoff = pd.Timestamp(f"{origin.date()} 23:00", tz=TZ)
    known = p.loc[:cutoff]
    w24 = known.tail(24)
    w168 = known.tail(168)
    step = (t - origin) / pd.Timedelta(hours=1)
    doy = t.dayofyear
    row = {
        "step": step,
        "hour": t.hour,
        "dow": t.dayofweek,
        "month": t.month,
        "is_weekend": int(t.dayofweek >= 5),
        "is_holiday": int(f"{t:%Y-%m-%d}" in HOLIDAYS),
        "doy_sin": np.sin(2 * np.pi * doy / 365.25),
        "doy_cos": np.cos(2 * np.pi * doy / 365.25),
        "hour_sin": np.sin(2 * np.pi * t.hour / 24),
        "hour_cos": np.cos(2 * np.pi * t.hour / 24),
        "p_lag24": _asof(p, t - pd.Timedelta(hours=24)),
        "p_lag48": _asof(p, t - pd.Timedelta(hours=48)),
        "p_lag168": _asof(p, t - pd.Timedelta(hours=168)),
        "p_origin": _asof(p, origin),
        "p_mean24": float(w24.mean()),
        "p_min24": float(w24.min()),
        "p_max24": float(w24.max()),
        "p_std24": float(w24.std()),
        "p_mean168": float(w168.mean()),
        "p_min168": float(w168.min()),
        "p_max168": float(w168.max()),
    }
    for c in RENEW_COLS:
        if c in panel.columns:
            row[f"fc_{c}"] = float(panel.at[t, c]) if t in panel.index else np.nan
    return row


def build_frame(panel: pd.DataFrame, origins: list[tuple]) -> pd.DataFrame:
    rows = []
    for origin, targets in origins:
        for t in targets:
            r = feature_row(panel, origin, t)
            r["origin"] = origin
            r["target"] = t
            r["y"] = _asof(panel["price"], t)
            rows.append(r)
    df = pd.DataFrame(rows)
    df["lead_days"] = (
        df["target"].dt.normalize() - df["origin"].dt.normalize()
    ).dt.days
    return df


FEATURES = [
    "step", "hour", "dow", "month", "is_weekend", "is_holiday",
    "doy_sin", "doy_cos", "hour_sin", "hour_cos", "lead_days",
    "p_lag24", "p_lag48", "p_lag168", "p_origin",
    "p_mean24", "p_min24", "p_max24", "p_std24",
    "p_mean168", "p_min168", "p_max168",
]


def renewable_features(panel: pd.DataFrame) -> list[str]:
    """Names of the renewable columns that `feature_row` actually emits."""
    return [f"fc_{c}" for c in RENEW_COLS if c in panel.columns]
