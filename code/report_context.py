"""Export the panel-level facts the report quotes into output/report_context.json.

Runs in the environment that has pyarrow installed (the modelling environment); the
document builder only needs python-docx and reads the JSON produced here.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "output"
TZ = "Europe/Berlin"


def main() -> int:
    price = pd.read_parquet(DATA / "price.parquet")["price"]
    neg = price < 0
    runs = (neg != neg.shift()).cumsum()
    run_sizes = price[neg].groupby(runs[neg]).size()

    renew = pd.read_parquet(DATA / "renewables_forecast.parquet")
    ctx = {
        "n_hours": int(len(price)),
        "start": str(price.index.min()),
        "end": str(price.index.max()),
        "missing": int(price.isna().sum()),
        "neg_hours": int(neg.sum()),
        "neg_share_pct": float(100 * neg.mean()),
        "mean_price": float(price.mean()),
        "median_price": float(price.median()),
        "min_price": float(price.min()),
        "min_price_at": str(price.idxmin()),
        "max_price": float(price.max()),
        "longest_neg_run_h": int(run_sizes.max()) if len(run_sizes) else 0,
        "mean_neg_run_h": float(run_sizes.mean()) if len(run_sizes) else 0.0,
        "n_neg_runs": int(len(run_sizes)),
        "neg_by_year": {
            str(y): {
                "neg": int(g.lt(0).sum()),
                "n": int(len(g)),
                "pct": float(100 * g.lt(0).mean()),
                "mean": float(g.mean()),
            }
            for y, g in price.groupby(price.index.year)
        },
        "renew": {
            "rows": int(len(renew)),
            "start": str(renew.index.min()),
            "solar_nonnull": int(renew["Solar"].notna().sum()),
            "total_nonnull": int(renew["Renewables total"].notna().sum()),
        },
    }
    (OUT / "report_context.json").write_text(
        json.dumps(ctx, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"saved {OUT / 'report_context.json'}")
    print(f"hours={ctx['n_hours']}, neg={ctx['neg_hours']} ({ctx['neg_share_pct']:.2f}%), "
          f"longest run={ctx['longest_neg_run_h']}h, renewables rows={ctx['renew']['rows']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
