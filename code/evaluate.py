"""Unified evaluation framework: fixed test window, MAE/RMSE by horizon."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def load_panel() -> pd.DataFrame:
    """Load price + renewables + load into one hourly panel."""
    price = pd.read_parquet(DATA / "price.parquet")
    price.columns = ["price"] if price.ndim == 2 else None
    df = price.to_frame("price") if price.ndim == 1 else price

    for name in ["renewables_forecast", "load_forecast"]:
        p = DATA / f"{name}.parquet"
        if p.exists():
            other = pd.read_parquet(p)
            if isinstance(other, pd.DataFrame):
                if other.index.duplicated().any():
                    other = other[~other.index.duplicated(keep="last")]
                df = df.join(other, how="left")
            else:
                df = df.join(other.rename(name), how="left")
    return df


def split_train_test(df: pd.DataFrame, test_weeks: int = 10):
    """Last `test_weeks` weeks = test. Returns train, test (both hourly frames)."""
    end = df.index.max()
    start = end - pd.Timedelta(weeks=test_weeks)
    train = df[df.index < start]
    test = df[df.index >= start]
    return train, test


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    m = ~np.isnan(y_true) & ~np.isnan(y_pred)
    yt, yp = y_true[m], y_pred[m]
    return {
        "MAE": float(np.mean(np.abs(yt - yp))),
        "RMSE": float(np.sqrt(np.mean((yt - yp) ** 2))),
        "n": int(m.sum()),
    }


def metrics_by_step(steps, y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """MAE/RMSE keyed by forecast step (1..H).

    `steps` is the step-ahead index of each scored observation, so every model
    must supply the origin/step its prediction belongs to.
    """
    steps = np.asarray(steps, dtype=int)
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return {int(s): metrics(y_true[steps == s], y_pred[steps == s])
            for s in np.unique(steps)}


def metrics_by_horizon(y_true: np.ndarray, y_pred: np.ndarray, horizon: int = 168) -> dict:
    """Positional fallback for models that predict one contiguous block from a
    single origin: step = position within the test window modulo `horizon`."""
    steps = np.arange(len(y_true)) % horizon + 1
    return metrics_by_step(steps, y_true, y_pred)


def _weighted_mae(by_step: dict, lo: int, hi: int) -> float:
    rows = [(v["MAE"], v["n"]) for s, v in by_step.items() if lo <= s <= hi and v["n"]]
    if not rows:
        return float("nan")
    return float(sum(m * n for m, n in rows) / sum(n for _, n in rows))


def summarize(name: str, y_true, y_pred, steps=None, horizon: int = 168) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if steps is None:
        steps = np.arange(len(y_true)) % horizon + 1
    r = metrics(y_true, y_pred)
    by_step = metrics_by_step(steps, y_true, y_pred)
    r["MAE_h1_24"] = _weighted_mae(by_step, 1, 24)
    r["MAE_h25_168"] = _weighted_mae(by_step, 25, 168)
    r["MAE_h24"] = r["MAE_h1_24"]      # backwards-compatible aliases
    r["MAE_h168"] = r["MAE_h25_168"]
    r["steps_max"] = int(max(by_step)) if by_step else 0
    r["name"] = name
    return r


if __name__ == "__main__":
    df = load_panel()
    train, test = split_train_test(df)
    print(f"panel cols: {list(df.columns)}")
    print(f"train: {len(train)} rows ({train.index[0]} .. {train.index[-1]})")
    print(f"test:  {len(test)} rows ({test.index[0]} .. {test.index[-1]})")
