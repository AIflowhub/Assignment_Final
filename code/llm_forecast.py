"""Option A: LLM-generated day-ahead price forecasts, for comparison with seasonal
naive, SARIMAX and LightGBM on the same test window, the same origins and the same
metrics (MAE / RMSE).

Provider: any Anthropic-compatible /v1/messages endpoint (the study uses GLM served
through an Anthropic-protocol gateway). Credentials are read from the environment
variables LLM_BASE_URL and LLM_API_KEY (or --base-url / --api-key-env to override,
or the ANTHROPIC_* names); they are never written to any file, log or output.

Protocol (fixed before seeing results, documented in the report):
  * Forecast origins: 12:00 Europe/Berlin each day (the DE day-ahead auction for
    day D clears around 12:15 on D-1, so this is the realistic information set).
  * Horizon: day-ahead — origin 12:00 D-1 -> the 24 hours of day D (the same 71
    origins as every other model in the study).
  * Context: the last `--hist-days` days of hourly prices, compact one-line-per-day
    CSV. Calendar facts for the target day: weekday, month, German public holiday.
  * Ablation `--context`: "price" (prices + calendar only) vs "renewables"
    (also the day-ahead wind/solar forecast for the target hours).
  * Determinism: temperature 0, top_p 1, fixed system prompt, no tools.
  * Output contract: JSON {"forecast": [<24 numbers>]}. Responses are validated
    (length, numeric, plausible range); malformed answers are retried once with a
    repair instruction, then recorded as failures - never silently coerced.

Every raw request/response pair is cached under data/_cache/llm/, so reruns are
free and the exact prompts are auditable.

Outputs:
    output/llm_forecasts.csv              origin, step, y_true, y_pred, condition, model
    output/llm_summary_day_{condition}.csv   MAE/RMSE/bias, call stats
    output/llm_mae_by_step_{condition}.csv   MAE per step 1..24
    output/llm_prompts_{condition}.jsonl     prompt sent for each origin (audit)

Usage:
  python code/llm_forecast.py --list-models
  python code/llm_forecast.py --context price --max-origins 3   # smoke test
  python code/llm_forecast.py --context price
  python code/llm_forecast.py --context renewables
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "output"
CACHE = DATA / "_cache" / "llm"
TZ = "Europe/Berlin"

DEFAULT_BASE_URL = os.environ.get(
    "LLM_BASE_URL", os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com"))
DEFAULT_MODEL = os.environ.get("LLM_MODEL", "glm-5.3-flash")

# German public holidays (national + the ones that move prices). Fixed dates plus
# the Easter-based ones, computed for the years we need.
EASTER = {"2020-04-12", "2021-04-04", "2022-04-17", "2023-04-09", "2024-03-31",
          "2025-04-20", "2026-04-05"}
FIXED_HOLIDAYS = ["01-01", "05-01", "10-03", "12-25", "12-26"]


def holidays_for(years) -> set:
    hol = set()
    for y in years:
        for md in FIXED_HOLIDAYS:
            hol.add(f"{y}-{md}")
    for e in EASTER:
        e = pd.Timestamp(e)
        hol.add(f"{e:%Y-%m-%d}")                             # Easter Sunday
        for off in (-2, 1):                                  # Karfreitag, Ostermontag
            hol.add(f"{(e + pd.Timedelta(days=off)):%Y-%m-%d}")
        hol.add(f"{(e + pd.Timedelta(days=39)):%Y-%m-%d}")   # Ascension
        hol.add(f"{(e + pd.Timedelta(days=50)):%Y-%m-%d}")   # Whit Monday
    return hol


HOLIDAYS = holidays_for(range(2020, 2027))


def log(msg: str) -> None:
    print(msg, flush=True)


# ------------------------------------------------------------------ data loading
def load_panel() -> pd.DataFrame:
    price = pd.read_parquet(DATA / "price.parquet")
    if isinstance(price, pd.Series):
        price = price.to_frame("price")
    if len(price.columns) == 1:
        price.columns = ["price"]
    df = price.copy()
    p = DATA / "renewables_forecast.parquet"
    if p.exists():
        renew = pd.read_parquet(p)
        renew = renew[~renew.index.duplicated(keep="last")]
        df = df.join(renew, how="left")
    return df.sort_index()


def day_start(ts: pd.Timestamp) -> pd.Timestamp:
    return pd.Timestamp(ts.date(), tz=TZ)


def origin_grid(test_start: pd.Timestamp, test_end: pd.Timestamp) -> list:
    """(origin, target_hour_list) pairs. Origin is 12:00 local on D-1, targets are
    the 24 hours of day D — identical to the grid every other model is scored on."""
    out = []
    d = day_start(test_start)
    while d < test_end:
        origin = d - pd.Timedelta(hours=12)
        targets = [d + pd.Timedelta(hours=h) for h in range(24)]
        out.append((origin, targets))
        d += pd.Timedelta(days=1)
    return out


# ------------------------------------------------------------------ prompt build
def fmt_day(day: pd.Series) -> str:
    return ",".join("nan" if pd.isna(v) else f"{v:.2f}" for v in day.to_numpy())


def calendar_lines(targets: list) -> str:
    days = sorted({t.normalize() for t in targets})
    lines = []
    for d in days:
        ds = f"{d:%Y-%m-%d}"
        tag = " (public holiday)" if ds in HOLIDAYS else ""
        lines.append(f"{ds}: {d.day_name()}, month {d.month}{tag}")
    return "\n".join(lines)


def build_prompt(df: pd.DataFrame, origin, targets, context: str,
                 hist_days: int) -> str:
    end = origin
    start = end - pd.Timedelta(days=hist_days)
    hist = df.loc[(df.index >= start) & (df.index < end), "price"]
    lines = []
    for day, chunk in hist.groupby(hist.index.normalize()):
        if len(chunk) >= 20:
            lines.append(f"{day:%Y-%m-%d} {fmt_day(chunk)}")
    history = "\n".join(lines) if lines else "(no history)"

    head = (
        "You are forecasting German (DE-LU) day-ahead electricity prices in EUR/MWh.\n"
        f"Forecast origin: {origin:%Y-%m-%d %H:%M} {origin.tzname()}. "
        "Each historical line lists the hourly prices for one local day, 00:00-23:00.\n\n"
        "HISTORICAL HOURLY PRICES (oldest first):\n"
        f"{history}\n\n"
        "TARGET PERIOD\n"
        f"{calendar_lines(targets)}\n"
        f"Number of hours to forecast: {len(targets)}\n"
    )
    if context == "renewables" and "Renewables total" in df.columns:
        rows = []
        for t in targets:
            v = df.at[t, "Renewables total"] if t in df.index else np.nan
            rows.append("nan" if pd.isna(v) else f"{v:.0f}")
        head += (
            "DAY-AHEAD FORECAST RENEWABLES OUTPUT (wind + solar, MW, one value per "
            "target hour, same order):\n" + ",".join(rows) + "\n"
        )
    head += (
        "\nTASK\n"
        "Produce one price forecast per target hour. Use the daily shape, the weekly "
        "pattern, holidays, and (if given) renewable output. Prices can be negative; "
        "do not clip them at zero.\n"
        'Respond with JSON only, exactly: {"forecast": [<number>, ...]} with '
        f"{len(targets)} numbers in the target-hour order."
    )
    return head


# ----------------------------------------------------------------------- API call
def api_call(prompt: str, model: str, base_url: str, api_key: str,
             max_tokens: int, cache_key: str):
    """Returns (parsed_json, meta). Caches raw response by prompt hash."""
    cpath = CACHE / f"{cache_key}.json"
    if cpath.exists():
        d = json.loads(cpath.read_text(encoding="utf-8"))
        return d["parsed"], {**d["meta"], "cached": True}

    body = {
        "model": model,
        "max_tokens": max_tokens,
        "temperature": 0,
        "top_p": 1,
        "system": "You are a precise quantitative forecaster. You output only valid JSON.",
        "messages": [{"role": "user", "content": prompt}],
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/messages",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {api_key}",
                 "anthropic-version": "2023-06-01"},
        method="POST",
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=300) as r:
        resp = json.loads(r.read())
    elapsed = time.time() - t0
    text = "".join(b.get("text", "") for b in resp.get("content", [])
                   if b.get("type") == "text")
    usage = resp.get("usage", {})
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        s, e = text.find("{"), text.rfind("}")
        parsed = json.loads(text[s:e + 1]) if s >= 0 and e > s else None
    meta = {"elapsed_s": round(elapsed, 2), "model": resp.get("model", model),
            "input_tokens": usage.get("input_tokens"),
            "output_tokens": usage.get("output_tokens"),
            "raw": text[:4000]}
    cpath.parent.mkdir(parents=True, exist_ok=True)
    cpath.write_text(json.dumps({"parsed": parsed, "meta": meta}, ensure_ascii=False),
                     encoding="utf-8")
    return parsed, meta


def validate(parsed, n: int):
    if not isinstance(parsed, dict):
        return False, None, "not a JSON object"
    vals = parsed.get("forecast")
    if not isinstance(vals, list):
        return False, None, "missing 'forecast' list"
    if len(vals) != n:
        return False, None, f"expected {n} values, got {len(vals)}"
    try:
        arr = np.asarray([float(v) for v in vals], dtype=float)
    except (TypeError, ValueError):
        return False, None, "non-numeric value"
    if not np.isfinite(arr).all():
        return False, None, "non-finite value"
    if (arr < -1000).any() or (arr > 3000).any():
        return False, None, "implausible magnitude"
    return True, arr, "ok"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="LLM day-ahead price forecasts (Option A, Anthropic protocol)")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL)
    ap.add_argument("--api-key-env", default="LLM_API_KEY")
    ap.add_argument("--context", choices=["price", "renewables"], default="price")
    ap.add_argument("--hist-days", type=int, default=14)
    ap.add_argument("--test-weeks", type=int, default=10)
    ap.add_argument("--max-origins", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--sleep", type=float, default=0.5)
    ap.add_argument("--list-models", action="store_true")
    args = ap.parse_args(argv)

    key = os.environ.get(args.api_key_env, "").strip() or os.environ.get(
        "ANTHROPIC_AUTH_TOKEN", "").strip()
    if not key:
        log(f"ERROR: environment variable {args.api_key_env} is not set.")
        return 2

    if args.list_models:
        req = urllib.request.Request(
            f"{args.base_url.rstrip('/')}/v1/models",
            headers={"Authorization": f"Bearer {key}",
                     "anthropic-version": "2023-06-01"})
        with urllib.request.urlopen(req, timeout=60) as r:
            d = json.loads(r.read())
        for m in d.get("data", []):
            log(f"  {m.get('id')}")
        return 0

    df = load_panel()
    test_start = df.index.max().normalize() - pd.Timedelta(weeks=args.test_weeks)
    test_end = df.index.max().normalize() + pd.Timedelta(days=1)
    origins = origin_grid(test_start, test_end)
    if args.max_origins:
        origins = origins[:args.max_origins]
    log(f"origin grid: {len(origins)} origins, context={args.context}, "
        f"model={args.model}")

    rows, prompts, fails = [], [], 0
    for i, (origin, targets) in enumerate(origins, 1):
        prompt = build_prompt(df, origin, targets, args.context, args.hist_days)
        ck = hashlib.sha256(
            f"{args.model}|day|{args.context}|{args.hist_days}|{prompt}".encode("utf-8")
        ).hexdigest()[:20]
        prompts.append({"origin": str(origin), "n_targets": len(targets),
                        "prompt": prompt, "cache_key": ck})
        try:
            parsed, meta = api_call(prompt, args.model, args.base_url, key,
                                    args.max_tokens, ck)
            ok, arr, why = validate(parsed, len(targets))
            if not ok:
                log(f"  [{i}/{len(origins)}] {origin:%Y-%m-%d} invalid ({why}) -> repair retry")
                repair = prompt + ("\n\nYour previous answer was invalid (" + why +
                                   "). Return ONLY the JSON object with exactly "
                                   f"{len(targets)} numbers.")
                parsed, meta = api_call(repair, args.model, args.base_url, key,
                                        args.max_tokens, ck + "_r")
                ok, arr, why = validate(parsed, len(targets))
            if not ok:
                fails += 1
                log(f"  [{i}/{len(origins)}] {origin:%Y-%m-%d} FAILED: {why}")
                continue
            for j, t in enumerate(targets):
                y = df.at[t, "price"] if t in df.index else np.nan
                rows.append({"origin": origin, "target": t, "step": j + 1,
                             "y_true": y, "y_pred": float(arr[j]),
                             "condition": args.context, "model": args.model})
            log(f"  [{i}/{len(origins)}] {origin:%Y-%m-%d} ok "
                f"({meta.get('elapsed_s')}s{' cached' if meta.get('cached') else ''})")
        except urllib.error.HTTPError as e:
            fails += 1
            log(f"  [{i}/{len(origins)}] HTTP {e.code}: {e.read()[:200]}")
        except Exception as e:  # noqa: BLE001
            fails += 1
            log(f"  [{i}/{len(origins)}] error: {type(e).__name__}: {str(e)[:120]}")
        time.sleep(args.sleep)

    if not rows:
        log("no forecasts produced")
        return 1

    res = pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True)
    res.to_csv(OUT / "llm_forecasts.csv", index=False)
    (OUT / f"llm_prompts_{args.context}.jsonl").write_text(
        "\n".join(json.dumps(p, ensure_ascii=False) for p in prompts),
        encoding="utf-8")

    res["abs_err"] = (res["y_true"] - res["y_pred"]).abs()
    m = res.groupby("step")["abs_err"].mean().rename("mae_by_step").reset_index()
    m.to_csv(OUT / f"llm_mae_by_step_{args.context}.csv", index=False)
    ok = res["y_true"].notna()
    err = res.loc[ok, "y_true"] - res.loc[ok, "y_pred"]
    neg = ok & (res["y_true"] < 0)
    summary = {
        "condition": args.context, "model": args.model,
        "origins_ok": int(res["origin"].nunique()), "origins_failed": fails,
        "n": int(ok.sum()),
        "MAE": float(err.abs().mean()),
        "RMSE": float(np.sqrt((err ** 2).mean())),
        "bias": float(err.mean()),
        "MAE_neg_hours": (float((res.loc[neg, "y_true"] - res.loc[neg, "y_pred"])
                                .abs().mean()) if neg.any() else float("nan")),
        "MAE_pos_hours": float((res.loc[ok & (res.y_true >= 0), "y_true"]
                                - res.loc[ok & (res.y_true >= 0), "y_pred"]).abs().mean()),
    }
    pd.DataFrame([summary]).to_csv(
        OUT / f"llm_summary_day_{args.context}.csv", index=False)
    log(f"\nday/{args.context}: MAE={summary['MAE']:.2f} RMSE={summary['RMSE']:.2f} "
        f"bias={summary['bias']:+.2f} n={summary['n']} "
        f"failures={summary['origins_failed']}/{len(origins)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
