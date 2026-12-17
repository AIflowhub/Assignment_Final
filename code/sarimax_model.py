"""SARIMAX baseline with Fourier seasonality.

A seasonal ARIMA with a 24-period seasonal term is impractical to refit at every
origin over a multi-year hourly series, so seasonality enters as Fourier terms
(daily and weekly harmonics) plus weekend/holiday dummies as exogenous regressors.
This is the standard "SARIMAX with deterministic seasonality" formulation and is
what the report describes; it keeps a full refit per origin feasible (~1-2 s).

Public entry point: `forecast_grid(panel, origins)` -> long DataFrame with
origin/target/step/lead_days/y/y_pred, matching train.py's schema.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import features as F  # noqa: E402


EPOCH = pd.Timestamp("2020-01-01", tz="UTC")


def fourier_frame(idx: pd.DatetimeIndex) -> pd.DataFrame:
    """Deterministic daily + weekly harmonics and calendar dummies.

    The weekly harmonics are anchored to an absolute epoch, not to the start of
    `idx`. Anchoring per-slice makes the phase of the history and the phase of the
    forecast window discontinuous, which feeds the model a spurious seasonal signal
    (it produced MAE ~308 EUR/MWh). Absolute hours fix that.
    """
    idx = pd.DatetimeIndex(idx)
    h = idx.hour.to_numpy(dtype=float)
    dow = idx.dayofweek.to_numpy(dtype=float)
    t_hours = ((idx.tz_convert("UTC") - EPOCH) / pd.Timedelta(hours=1)).to_numpy(dtype=float)
    df = pd.DataFrame(index=idx)
    for k in (1, 2):
        df[f"d_sin{k}"] = np.sin(2 * np.pi * k * h / 24)
        df[f"d_cos{k}"] = np.cos(2 * np.pi * k * h / 24)
    for k in (1, 2):
        df[f"w_sin{k}"] = np.sin(2 * np.pi * k * t_hours / 168)
        df[f"w_cos{k}"] = np.cos(2 * np.pi * k * t_hours / 168)
    df["is_weekend"] = (dow >= 5).astype(float)
    df["is_holiday"] = [float(f"{t:%Y-%m-%d}" in F.HOLIDAYS) for t in idx]
    return df


def forecast_grid(panel: pd.DataFrame, origins: list[tuple], window_days: int = 60,
                  order: tuple = (1, 1, 1), maxiter: int = 60,
                  verbose: bool = True) -> pd.DataFrame:
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    p = panel["price"]
    rows = []
    for i, (origin, targets) in enumerate(origins, 1):
        cutoff = pd.Timestamp(f"{origin.date()} 23:00", tz=F.TZ)
        hist = p.loc[:cutoff].tail(window_days * 24)
        if len(hist) < 24 * 14:
            if verbose:
                print(f"  [{i}/{len(origins)}] {origin:%Y-%m-%d} skipped (short history)",
                      flush=True)
            continue
        ex_hist = fourier_frame(pd.DatetimeIndex(hist.index))
        try:
            mod = SARIMAX(hist.to_numpy(dtype=float), exog=ex_hist.to_numpy(),
                          order=order, trend="c", enforce_stationarity=True,
                          enforce_invertibility=True)
            res = mod.fit(disp=False, maxiter=maxiter)
            idx_f = pd.DatetimeIndex(targets)
            ex_fut = fourier_frame(idx_f)
            fc = res.forecast(steps=len(targets), exog=ex_fut.to_numpy())
            fc = np.asarray(fc, dtype=float)
        except Exception as e:  # noqa: BLE001
            if verbose:
                print(f"  [{i}/{len(origins)}] {origin:%Y-%m-%d} FAILED: "
                      f"{type(e).__name__}: {str(e)[:80]}", flush=True)
            continue
        for j, t in enumerate(targets):
            rows.append({
                "origin": origin, "target": t, "step": j + 1,
                "lead_days": (t.normalize() - origin.normalize()).days,
                "y": float(p.asof(t)) if pd.notna(p.asof(t)) else np.nan,
                "y_pred": float(fc[j]) if np.isfinite(fc[j]) else np.nan,
            })
        if verbose:
            print(f"  [{i}/{len(origins)}] {origin:%Y-%m-%d} ok", flush=True)

    return pd.DataFrame(rows)
