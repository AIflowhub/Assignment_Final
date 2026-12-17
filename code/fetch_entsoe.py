"""Fetch DE-LU day-ahead prices, renewables forecast, load from ENTSO-E; cache to parquet."""
import os
import sys
from pathlib import Path

import pandas as pd

from entsoe import EntsoePandasClient

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)

START = pd.Timestamp("2020-01-01 00:00", tz="Europe/Berlin")
END = pd.Timestamp("2026-11-30 23:00", tz="Europe/Berlin")
ZONE = "DE-LU"


def fetch_chunked(fn, name, freq):
    """ENTSO-E caps ranges (~1yr); fetch in 6-month chunks and concat."""
    out = []
    cur = START
    while cur < END:
        nxt = min(cur + pd.DateOffset(months=6), END)
        for attempt in range(3):
            try:
                s = fn(cur, nxt)
                break
            except Exception as e:
                if attempt == 2:
                    print(f"  FAIL {name} {cur:%Y-%m}: {e}")
                    s = None
                else:
                    import time
                    time.sleep(10)
        if s is not None:
            out.append(s)
        cur = nxt
    if not out:
        return None
    if isinstance(out[0], pd.DataFrame):
        df = pd.concat(out)
        df = df[~df.index.duplicated(keep="last")]
        return df.sort_index()
    s = pd.concat(out)
    s = s[~s.index.duplicated(keep="last")]
    return s.sort_index()


def main():
    key = os.environ.get("ENTSOE_API_KEY", "").strip()
    if not key:
        sys.exit("Set ENTSOE_API_KEY env var first (token from ENTSO-E Transparency Platform)")
    client = EntsoePandasClient(api_key=key)

    print("fetch day-ahead prices ...")
    price = fetch_chunked(
        lambda a, b: client.query_day_ahead_prices(ZONE, start=a, end=b),
        "price", "h",
    )
    if price is not None:
        price.to_frame("price").to_parquet(DATA / "price.parquet")
        print(f"  price: {len(price)} rows, {price.index[0]} .. {price.index[-1]}")

    print("fetch wind/solar forecast ...")
    renew = fetch_chunked(
        lambda a, b: client.query_wind_and_solar_forecast(ZONE, start=a, end=b, psr_type=None),
        "renew", "h",
    )
    if renew is not None:
        renew.to_parquet(DATA / "renewables_forecast.parquet")
        print(f"  renewables: {renew.shape}")

    print("fetch load forecast ...")
    load = fetch_chunked(
        lambda a, b: client.query_load_forecast(ZONE, start=a, end=b),
        "load", "h",
    )
    if load is not None:
        load.to_parquet(DATA / "load_forecast.parquet")
        print(f"  load: {load.shape}")


if __name__ == "__main__":
    main()
