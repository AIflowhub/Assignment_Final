"""Report figures that are derived from model outputs (not from the EDA script).

    output/fig_mae_by_step.png     MAE vs forecast step for every model
    output/fig_prob_calendar.png   predicted negative-price probability calendar
    output/fig_scatter_pred.png    predicted vs actual, test window, LightGBM
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"

plt.rcParams.update({"figure.dpi": 150, "font.size": 9, "axes.grid": True,
                     "grid.alpha": 0.25, "axes.spines.top": False,
                     "axes.spines.right": False})
COLORS = {"naive24": "#7f8c8d", "naive168": "#bdc3c7", "sarimax": "#2980b9",
          "lgbm_norenew": "#e67e22", "lgbm": "#c0392b"}


def local(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, utc=True).dt.tz_convert("Europe/Berlin")


def mae_by_step():
    files = sorted(OUT.glob("metrics_by_step_*.csv"))
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    final = {}
    for f in files:
        name = f.stem.replace("metrics_by_step_", "")
        d = pd.read_csv(f)
        ax.plot(d["step"], d["MAE"], marker="o", ms=3, lw=1.4,
                color=COLORS.get(name), label=name)
        final[name] = float(d["MAE"].mean())
    ax.set_xlabel("forecast step (hours ahead of the 12:00 origin)")
    ax.set_ylabel("MAE (EUR/MWh)")
    ax.set_title("Error by forecast step, test window 2026-09-21 to 11-30")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "fig_mae_by_step.png")
    print("mae by step means:", {k: round(v, 2) for k, v in final.items()})


def prob_calendar():
    p = OUT / "neg_oof.csv"
    if not p.exists():
        print("neg_oof.csv missing, skipping calendar")
        return
    d = pd.read_csv(p)
    d["target"] = local(d["target"])
    d = d[d["target"] >= pd.Timestamp("2026-09-01", tz="Europe/Berlin")]
    if d.empty:
        print("no 2026-09+ rows in neg_oof, skipping calendar")
        return
    d["date"] = d["target"].dt.normalize()
    piv = d.pivot_table(index="date", columns="hour", values="p_cal", aggfunc="mean") * 100
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    im = ax.imshow(piv.to_numpy(), aspect="auto", origin="lower", cmap="Reds",
                   extent=[-0.5, 23.5, 0, len(piv)], vmin=0, vmax=max(20, piv.to_numpy().max()))
    ax.set_yticks(np.arange(len(piv)) + 0.5)
    ax.set_yticklabels([f"{d:%m-%d}" for d in piv.index], fontsize=7)
    ax.set_xticks(range(0, 24, 2))
    ax.set_xlabel("hour of day")
    ax.set_ylabel("date (2026)")
    ax.set_title("Predicted probability of a negative price (%)")
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="P(price < 0) %")
    fig.tight_layout()
    fig.savefig(OUT / "fig_prob_calendar.png")
    print(f"saved {OUT / 'fig_prob_calendar.png'}, {len(piv)} days")


def scatter():
    p = OUT / "predictions_lgbm.csv"
    if not p.exists():
        print("predictions_lgbm.csv missing, skipping scatter")
        return
    d = pd.read_csv(p).dropna(subset=["y", "y_pred"])
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    ax.scatter(d["y"], d["y_pred"], s=4, alpha=0.35, color="#2c3e50")
    lo, hi = float(min(d["y"].min(), d["y_pred"].min())), float(max(d["y"].max(), d["y_pred"].max()))
    ax.plot([lo, hi], [lo, hi], "k--", lw=0.8)
    ax.axhline(0, color="#c0392b", lw=0.6, ls=":")
    ax.axvline(0, color="#c0392b", lw=0.6, ls=":")
    ax.set_xlabel("actual price (EUR/MWh)")
    ax.set_ylabel("LightGBM forecast (EUR/MWh)")
    ax.set_title("LightGBM, test window")
    fig.tight_layout()
    fig.savefig(OUT / "fig_scatter_pred.png")
    print(f"saved {OUT / 'fig_scatter_pred.png'}")


if __name__ == "__main__":
    mae_by_step()
    prob_calendar()
    scatter()
