"""Fetch DE-LU day-ahead prices, day-ahead wind/solar forecasts and load from
energy-charts.info (Bundesnetzagentur | SMARD.de, CC BY 4.0). No API token needed.

Token-free companion to `fetch_entsoe.py`. It writes the same parquet filenames
that `evaluate.load_panel()` expects, so downstream code is unchanged:

    data/price.parquet                 hourly 'price'            [EUR/MWh]
    data/renewables_forecast.parquet   hourly 'Solar', 'Wind onshore',
                                              'Wind offshore',
                                              'Renewables total' [MW]
    data/load_forecast.parquet         hourly 'Load'             [MW]   (see NOTE)
    data/generation_actual.parquet     hourly actual generation + cross-border
    data/_manifest.json                source, licence, ranges, gaps

NOTE on load: energy-charts exposes *actual* load, not a day-ahead load forecast.
We store it as `Load` and, in modelling, only use its lags (t-24, t-168) so that
no target-hour information leaks into a forecast.

The endpoint rate-limits aggressively (HTTP 429 on bursts >2 concurrent), so this
module fetches politely: one request at a time, a pause between calls, exponential
backoff on 429/5xx, and every raw block JSON cached under data/_cache/. A rerun
therefore resumes where it stopped instead of starting over.

Usage:
    python code/fetch_energy_charts.py                      # 2020-01-01..2026-11-30
    python code/fetch_energy_charts.py --start 2026-10-01 --end 2026-11-01 --quiet
    python code/fetch_energy_charts.py --rebuild            # ignore cache
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

BASE = "https://api.energy-charts.info"
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CACHE = DATA / "_cache"

TZ = "Europe/Berlin"
BZN = "DE-LU"
COUNTRY = "de"
DEFAULT_START = "2020-01-01"
DEFAULT_END = "2026-12-01"          # exclusive; keeps data through 2026-11-30

GEN_COLS = [
    "Load",
    "Residual load",
    "Solar",
    "Wind onshore",
    "Wind offshore",
    "Cross border electricity trading",
    "Hydro Run-of-River",
    "Biomass",
    "Fossil gas",
    "Fossil brown coal / lignite",
    "Fossil hard coal",
]
FORECAST_TYPES = ["solar", "wind_onshore", "wind_offshore"]
FORECAST_LABEL = {"solar": "Solar", "wind_onshore": "Wind onshore",
                  "wind_offshore": "Wind offshore"}

PAUSE = 0.6          # seconds between requests
MAX_RETRIES = 7


def log(msg: str) -> None:
    print(msg, flush=True)


def month_blocks(start: pd.Timestamp, end: pd.Timestamp, months: int = 1):
    cur = start
    while cur < end:
        nxt = min(cur + pd.DateOffset(months=months), end)
        yield cur, nxt
        cur = nxt


def to_hourly(unix, values, name: str) -> pd.Series:
    """UTC epoch seconds -> hourly mean series indexed in Europe/Berlin."""
    n = min(len(unix), len(values))
    idx = pd.to_datetime(pd.Series(unix[:n]), unit="s", utc=True).dt.tz_convert(TZ)
    vals = pd.to_numeric(pd.Series(values[:n]), errors="coerce").to_numpy()
    s = pd.Series(vals, index=idx, name=name)
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s.resample("h").mean()


def http_json(url: str, timeout: int = 90) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "dsh-research/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def cached_block(label: str, a: pd.Timestamp, b: pd.Timestamp, url: str,
                 rebuild: bool = False, quiet: bool = False) -> dict:
    """Fetch one block, cache raw JSON on disk; back off on 429/5xx."""
    path = CACHE / label / f"{a:%Y%m%d}_{b:%Y%m%d}.json"
    if path.exists() and not rebuild:
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            path.unlink(missing_ok=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    last = None
    for attempt in range(MAX_RETRIES):
        try:
            d = http_json(url)
            path.write_text(json.dumps(d, separators=(",", ":")), encoding="utf-8")
            time.sleep(PAUSE)
            return d
        except urllib.error.HTTPError as e:
            last = e
            if e.code == 429:
                wait = 20 + 10 * attempt
            elif 500 <= e.code < 600:
                wait = 5 * (attempt + 1)
            elif e.code == 404:
                raise RuntimeError(f"404 no data for {label} {a:%Y-%m}") from e
            else:
                raise
            if not quiet:
                log(f"    {label} {a:%Y-%m}: HTTP {e.code}, backoff {wait}s")
            time.sleep(wait)
        except Exception as e:  # noqa: BLE001 - truncation / timeout
            last = e
            time.sleep(min(3 * (attempt + 1), 15))
    raise RuntimeError(f"{type(last).__name__}: {str(last)[:90]}") from last


# ---------------------------------------------------------------- URL builders
def url_price(a, b):
    return f"{BASE}/price?bzn={BZN}&start={a:%Y-%m-%d}&end={b:%Y-%m-%d}"


def url_public_power(a, b):
    return f"{BASE}/public_power?country={COUNTRY}&start={a:%Y-%m-%d}&end={b:%Y-%m-%d}"


def url_forecast(pt):
    def _u(a, b):
        return (f"{BASE}/public_power_forecast?country={COUNTRY}"
                f"&production_type={pt}&start={a:%Y-%m-%d}&end={b:%Y-%m-%d}")
    return _u


# ------------------------------------------------------------------- parsers
def parse_price(d: dict) -> pd.Series:
    if not d.get("price"):
        raise RuntimeError("empty price payload")
    return to_hourly(d["unix_seconds"], d["price"], "price")


def parse_public_power(d: dict) -> pd.DataFrame:
    unix = d.get("unix_seconds") or []
    if not unix:
        raise RuntimeError("empty public_power payload")
    cols = {}
    for t in d.get("production_types", []):
        name = t.get("name")
        if name in GEN_COLS and t.get("data"):
            cols[name] = to_hourly(unix, t["data"], name)
    if not cols:
        raise RuntimeError("no usable production types")
    return pd.DataFrame(cols)


def parse_forecast(d: dict, label: str) -> pd.Series:
    vals = d.get("forecast_values") or []
    if not vals:
        raise RuntimeError("empty forecast payload")
    return to_hourly(d["unix_seconds"], vals, label)


def collect(label: str, url_fn, start, end, months: int, rebuild: bool,
            quiet: bool, newest_first: bool = False):
    """Fetch (or read from cache) every block, returning (payloads, gaps)."""
    blocks = list(month_blocks(start, end, months))
    if newest_first:
        blocks.reverse()
    payloads, gaps = [], []
    for i, (a, b) in enumerate(blocks, 1):
        try:
            payloads.append(cached_block(label, a, b, url_fn(a, b), rebuild, quiet))
            if not quiet:
                log(f"  [{i:>3}/{len(blocks)}] {label} {a:%Y-%m}")
        except Exception as e:  # noqa: BLE001
            if months > 1:
                ok = False
                for c, d in month_blocks(a, b, 1):
                    try:
                        payloads.append(cached_block(label, c, d, url_fn(c, d), rebuild, quiet))
                        ok = True
                    except Exception as e2:  # noqa: BLE001
                        gaps.append(f"{label}:{c:%Y-%m}")
                        if not quiet:
                            log(f"    MISS {label} {c:%Y-%m}: {str(e2)[:70]}")
                if ok:
                    continue
            gaps.append(f"{label}:{a:%Y-%m}")
            if not quiet:
                log(f"    MISS {label} {a:%Y-%m}: {str(e)[:70]}")
    return payloads, gaps


def concat_series(parts, end: pd.Timestamp) -> pd.Series:
    parts = [p for p in parts if p is not None and len(p)]
    if not parts:
        return pd.Series(dtype="float64")
    s = pd.concat(parts)
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s[s.index < end]


def concat_frames(parts, end: pd.Timestamp) -> pd.DataFrame:
    parts = [p for p in parts if p is not None and len(p)]
    if not parts:
        return pd.DataFrame()
    df = pd.concat(parts)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df[df.index < end]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="energy-charts DE-LU data fetch")
    ap.add_argument("--start", default=DEFAULT_START)
    ap.add_argument("--end", default=DEFAULT_END, help="exclusive end date")
    ap.add_argument("--rebuild", action="store_true", help="ignore cached blocks")
    ap.add_argument("--generations", action="store_true",
                    help="also fetch 21-series actual generation/load (slow: ~600KB per month)")
    ap.add_argument("--only", choices=["all", "price", "forecasts"], default="all",
                    help="restrict the run to one stage (cache is reused)")
    ap.add_argument("--pace", type=float, default=None,
                    help="seconds between requests (raise it when hitting 429)")
    ap.add_argument("--newest-first", action="store_true",
                    help="fetch recent blocks first, so partial runs cover the test window")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    global PAUSE
    if args.pace is not None:
        PAUSE = max(0.0, float(args.pace))

    start = pd.Timestamp(args.start, tz=TZ)
    end = pd.Timestamp(args.end, tz=TZ)
    DATA.mkdir(exist_ok=True)
    t0 = time.time()

    manifest = {
        "source": "energy-charts.info (Bundesnetzagentur | SMARD.de)",
        "licence": "CC BY 4.0",
        "bidding_zone": BZN,
        "requested_range": [f"{start:%Y-%m-%d}", f"{end:%Y-%m-%d}"],
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "gaps": [],
        "files": {},
    }

    log("[1/4] day-ahead price ...")
    if args.only in ("all", "price"):
        raws, gaps = collect("price", url_price, start, end, 1, args.rebuild,
                             args.quiet, args.newest_first)
        manifest["gaps"] += gaps
        price = concat_series([parse_price(d) for d in raws], end)
        if price.empty:
            log("  FATAL: no price data")
            return 1
        price.name = "price"
        price.to_frame("price").to_parquet(DATA / "price.parquet")
        log(f"  price: {len(price)} hourly rows, {price.index.min()} .. {price.index.max()}, "
            f"missing values {int(price.isna().sum())}")
        manifest["files"]["price.parquet"] = {
            "rows": int(len(price)), "start": str(price.index.min()),
            "end": str(price.index.max()), "unit": "EUR/MWh",
            "missing": int(price.isna().sum())}
    else:
        log("  skipped (--only forecasts)")

    log("[2/4] actual generation + load ...")
    gen = pd.DataFrame()
    if args.generations:
        raws, gaps = collect("public_power", url_public_power, start, end, 1,
                             args.rebuild, args.quiet, args.newest_first)
        manifest["gaps"] += gaps
        gen = concat_frames([parse_public_power(d) for d in raws], end)
        gen = gen.reindex(columns=[c for c in GEN_COLS if c in gen.columns])
        if not gen.empty:
            gen.to_parquet(DATA / "generation_actual.parquet")
            log(f"  generation: {gen.shape}")
            manifest["files"]["generation_actual.parquet"] = {
                "rows": int(len(gen)), "cols": list(gen.columns), "unit": "MW (hourly mean)"}
    else:
        log("  skipped (pass --generations to include; ~600KB per month)")

    log("[3/4] day-ahead wind/solar forecast ...")
    fc, nonnull = {}, {}
    if args.only in ("all", "forecasts"):
        for pt in FORECAST_TYPES:
            label = f"cast_{pt}"
            raws, gaps = collect(label, url_forecast(pt), start, end, 3,
                                 args.rebuild, args.quiet, args.newest_first)
            manifest["gaps"] += gaps
            s = concat_series([parse_forecast(d, FORECAST_LABEL[pt]) for d in raws], end)
            if len(s):
                fc[s.name] = s
                nonnull[s.name] = int(s.notna().sum())
                log(f"  {s.name}: {len(s)} rows, non-null {nonnull[s.name]}")
        renew = pd.DataFrame(fc)
        if not renew.empty:
            total = pd.Series(0.0, index=renew.index)
            have = 0
            for c in renew.columns:
                if c.lower().startswith(("solar", "wind")):
                    total = total.add(renew[c].fillna(0.0))
                    have += 1
            if have:
                renew["Renewables total"] = total
            renew.to_parquet(DATA / "renewables_forecast.parquet")
            log(f"  renewables_forecast: {renew.shape}")
            manifest["files"]["renewables_forecast.parquet"] = {
                "rows": int(len(renew)), "cols": list(renew.columns),
                "unit": "MW (hourly mean)", "non_null": nonnull}
    else:
        log("  skipped (--only price)")

    log("[4/4] load panel ...")
    if not gen.empty and "Load" in gen.columns:
        load = gen["Load"].to_frame("Load")
        load.to_parquet(DATA / "load_forecast.parquet")
        manifest["files"]["load_forecast.parquet"] = {
            "rows": int(len(load)), "cols": ["Load"], "unit": "MW (hourly mean)",
            "note": "ACTUAL load, not a day-ahead forecast; use lags only"}
        log(f"  load: {len(load)} rows")

    manifest["elapsed_s"] = round(time.time() - t0, 1)
    manifest["cache_blocks"] = sum(1 for _ in CACHE.rglob("*.json")) if CACHE.exists() else 0
    (DATA / "_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"\ndone in {manifest['elapsed_s']}s; gaps: {len(manifest['gaps'])}")
    if manifest["gaps"]:
        log("gaps: " + ", ".join(manifest["gaps"][:20])
            + (" ..." if len(manifest["gaps"]) > 20 else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
