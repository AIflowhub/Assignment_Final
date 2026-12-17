"""EDA on the cached DE-LU panel: price distribution, negative-price regime,
seasonality, and the renewables -> price link.

Writes report-ready figures to output/:
    eda_price.png            time series + monthly band + negative hours/hour-of-day
    eda_neg_heatmap.png      negative-price share by month x hour of day
    eda_renewables.png       renewables forecast vs price (negative region marked)
    eda_yearly.png           yearly negative-hour count and price level

Run after `fetch_energy_charts.py` (or `fetch_entsoe.py`).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)

plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.grid": True,
                     "grid.alpha": 0.25, "axes.spines.top": False,
                     "axes.spines.right": False})

NEG = "#c0392b"


def load_panel() -> pd.DataFrame:
    df = pd.read_parquet(DATA / "price.parquet")
    if isinstance(df, pd.Series):
        df = df.to_frame("price")
    df.columns = ["price"] if len(df.columns) == 1 else df.columns
    for name in ["renewables_forecast", "load_forecast"]:
        p = DATA / f"{name}.parquet"
        if p.exists():
            other = pd.read_parquet(p)
            other = other[~other.index.duplicated(keep="last")]
            df = df.join(other, how="left")
    return df.sort_index()


def negative_table(df: pd.DataFrame) -> pd.DataFrame:
    y = df.assign(year=df.index.year).groupby("year")["price"].agg(
        neg_hours=lambda s: int((s < 0).sum()),
        hours="count", mean="mean", median="median",
        p05=lambda s: s.quantile(0.05), p95=lambda s: s.quantile(0.95),
        min="min",
    )
    y["neg_pct"] = 100 * y["neg_hours"] / y["hours"]
    return y


def main():
    df = load_panel()
    price = df["price"]
    print(f"rows: {len(df)}, range: {df.index.min()} .. {df.index.max()}")
    print(f"missing price values: {int(price.isna().sum())}")
    print(price.describe().round(2).to_string())

    neg = price < 0
    print(f"\nnegative hours: {int(neg.sum())} ({100 * neg.mean():.1f}%)")
    y = negative_table(df)
    print(y.round(1).to_string())
    y.to_csv(OUT / "eda_yearly.csv")

    hod = df.groupby(df.index.hour)["price"].agg(neg_share=lambda s: (s < 0).mean(),
                                                 mean="mean")
    print("\nnegative share by hour of day (%):")
    print((hod["neg_share"] * 100).round(1).to_string())

    # longest consecutive negative run
    runs = (neg != neg.shift()).cumsum()
    neg_runs = df[neg].groupby(runs[neg]).size()
    if len(neg_runs):
        print(f"\nlongest negative run: {int(neg_runs.max())} h "
              f"(mean run {neg_runs.mean():.1f} h)")
        print(f"most negative hour: {price.min():.1f} EUR/MWh at {price.idxmin()}")

    # ---------------------------------------------------------- figure 1
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5))
    ax = axes[0, 0]
    ax.plot(price.index, price.to_numpy(), lw=0.3, color="#2c3e50")
    ax.scatter(price.index[neg], price[neg], s=2, color=NEG, zorder=3,
               label=f"negative ({100 * neg.mean():.1f}% of hours)")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_title("DE-LU day-ahead price, hourly")
    ax.set_ylabel("EUR/MWh")
    ax.legend(loc="upper left", fontsize=8)

    m = df.groupby(pd.Grouper(freq="MS"))["price"].agg(
        mean="mean", median="median",
        p05=lambda s: s.quantile(0.05), p95=lambda s: s.quantile(0.95),
        neg_hours=lambda s: (s < 0).sum())
    ax = axes[0, 1]
    ax.plot(m.index, m["mean"], color="#2c3e50", label="mean")
    ax.fill_between(m.index, m["p05"], m["p95"], alpha=0.22, label="p05-p95")
    ax.fill_between(m.index, m["p05"], 0, where=m["p05"] < 0, alpha=0.35,
                    color=NEG, label="p05 below zero")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_title("Monthly mean with p05-p95 band")
    ax.legend(loc="upper left", fontsize=8)

    ax = axes[1, 0]
    ax.bar(m.index, m["neg_hours"], width=20, color=NEG)
    ax.set_title("Negative-price hours per month")
    ax.set_ylabel("hours")

    ax = axes[1, 1]
    ax.bar(hod.index, hod["neg_share"] * 100, color=NEG)
    ax.set_xlabel("hour of day (Europe/Berlin)")
    ax.set_ylabel("% of hours negative")
    ax.set_title("Negative-price share by hour of day")
    fig.tight_layout()
    fig.savefig(OUT / "eda_price.png")
    print(f"saved {OUT / 'eda_price.png'}")

    # ---------------------------------------------------------- figure 2
    piv = (df.assign(h=df.index.hour, m=df.index.to_period("M"))
             .groupby(["m", "h"])["price"].apply(lambda s: (s < 0).mean() * 100)
             .unstack("h"))
    fig, ax = plt.subplots(figsize=(13, 4.2))
    im = ax.imshow(piv.T.to_numpy(), aspect="auto", origin="lower", cmap="Reds",
                   extent=[0, len(piv), 0, 24], vmin=0)
    months = [str(p) for p in piv.index]
    ax.set_xticks(np.arange(len(months)) + 0.5)
    ax.set_xticklabels(months, rotation=90, fontsize=7)
    ax.set_ylabel("hour of day")
    ax.set_title("Share of hours with negative price (%) — month x hour")
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="% negative")
    fig.tight_layout()
    fig.savefig(OUT / "eda_neg_heatmap.png")
    print(f"saved {OUT / 'eda_neg_heatmap.png'}")

    # ---------------------------------------------------------- figure 3
    rcol = "Renewables total" if "Renewables total" in df.columns else (
        "Solar" if "Solar" in df.columns else None)
    if rcol:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
        ax = axes[0]
        d = df[[rcol, "price"]].dropna()
        ax.scatter(d[rcol] / 1000, d["price"], s=1, alpha=0.15, color="#2c3e50")
        n = d[d["price"] < 0]
        ax.scatter(n[rcol] / 1000, n["price"], s=4, alpha=0.6, color=NEG,
                   label="negative price")
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xlabel(f"{rcol} day-ahead forecast (GW)")
        ax.set_ylabel("price (EUR/MWh)")
        ax.set_title("Renewables forecast vs price")
        ax.legend(fontsize=8)

        ax = axes[1]
        q = df.assign(dec=pd.qcut(df[rcol], 10, duplicates="drop"))
        agg = q.groupby("dec", observed=True)["price"].agg(["mean", "median"])
        negshare = q.groupby("dec", observed=True)["price"].apply(lambda s: (s < 0).mean() * 100)
        ax.bar(range(len(agg)), agg["mean"], color="#2c3e50", alpha=0.8)
        ax2 = ax.twinx()
        ax2.plot(range(len(negshare)), negshare.to_numpy(), "o-", color=NEG)
        ax.set_xticks(range(len(agg)))
        ax.set_xticklabels([f"{i + 1}" for i in range(len(agg))])
        ax.set_xlabel(f"{rcol} decile (1 = lowest)")
        ax.set_ylabel("mean price (EUR/MWh)")
        ax2.set_ylabel("% negative hours", color=NEG)
        ax2.grid(False)
        ax.set_title("Price and negative-hour share by renewables decile")
        fig.tight_layout()
        fig.savefig(OUT / "eda_renewables.png")
        print(f"saved {OUT / 'eda_renewables.png'}")
    else:
        print("skip renewables figure: no renewables columns in panel")

    # ---------------------------------------------------------- figure 4
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.bar(y.index.astype(str), y["neg_hours"], color=NEG, alpha=0.85,
           label="negative hours")
    ax.set_ylabel("negative hours", color=NEG)
    ax.set_xlabel("year")
    ax2 = ax.twinx()
    ax2.plot(y.index.astype(str), y["neg_pct"], "o-", color="#2c3e50",
             label="% of hours")
    ax2.set_ylabel("% of hours negative")
    ax2.grid(False)
    ax.set_title("Negative-price hours by year")
    fig.tight_layout()
    fig.savefig(OUT / "eda_yearly.png")
    print(f"saved {OUT / 'eda_yearly.png'}")

    print("\nsummary:")
    print(f"  share of negative hours: {100 * neg.mean():.2f}%")
    print(f"  last-year share: {y['neg_pct'].iloc[-1]:.2f}%")
    print(f"  mean price: {price.mean():.1f}, median {price.median():.1f}")


if __name__ == "__main__":
    main()
