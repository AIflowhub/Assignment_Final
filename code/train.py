"""Train and evaluate day-ahead price models on one shared origin grid.

Every model is scored on exactly the same (origin, target) pairs, so MAE/RMSE are
comparable across models and the by-step decomposition is meaningful (unlike the
earlier positional shortcut in evaluate.metrics_by_horizon).

Models
  naive24    forecast = price at the same hour on D-1
  naive168   forecast = price at the same hour one week earlier
  lgbm       LightGBM, direct multi-horizon (one model, `step` as a feature)
  sarimax    SARIMAX with Fourier seasonality + day-ahead renewables exog (--models sarimax)

Outputs
  output/predictions_<model>.csv   origin, target, step, lead_days, y, y_pred
  output/model_summary.csv         one row per model
  output/metrics_by_step_<model>.csv
  output/feature_importance_lgbm.csv
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import features as F  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)

TRAIN_START = "2022-01-01"          # renewables forecasts start here


def log(msg: str) -> None:
    print(msg, flush=True)


def metrics_by_step(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("step").apply(
        lambda d: pd.Series({
            "n": len(d),
            "MAE": float(np.mean(np.abs(d["y"] - d["y_pred"]))),
            "RMSE": float(np.sqrt(np.mean((d["y"] - d["y_pred"]) ** 2))),
            "bias": float(np.mean(d["y_pred"] - d["y"])),
        }), include_groups=False)
    return g.reset_index()


def summarize(name: str, df: pd.DataFrame, elapsed: float | None = None) -> dict:
    d = df.dropna(subset=["y", "y_pred"])
    err = d["y"] - d["y_pred"]
    neg = d["y"] < 0
    r = {
        "model": name,
        "n": int(len(d)),
        "MAE": float(err.abs().mean()),
        "RMSE": float(np.sqrt((err ** 2).mean())),
        "bias": float((-err).mean()),
        "MAE_neg_hours": float(err[neg].abs().mean()) if neg.any() else np.nan,
        "MAE_pos_hours": float(err[~neg].abs().mean()) if (~neg).any() else np.nan,
        "n_neg_hours": int(neg.sum()),
    }
    if elapsed is not None:
        r["fit_predict_s"] = round(elapsed, 1)
    return r


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="train/evaluate day-ahead price models")
    ap.add_argument("--models", default="naive24,naive168,lgbm")
    ap.add_argument("--test-weeks", type=int, default=10)
    ap.add_argument("--train-start", default=TRAIN_START)
    ap.add_argument("--no-renewables", action="store_true",
                    help="drop wind/solar forecast features (ablation)")
    ap.add_argument("--tag", default="",
                    help="suffix for this run's model name/outputs, e.g. norenew")
    args = ap.parse_args(argv)

    t_all = time.time()
    panel = F.load_panel()
    renew_feats = [] if args.no_renewables else F.renewable_features(panel)
    log(f"panel: {panel.shape}, cols={list(panel.columns)}")
    log(f"renewable features: {renew_feats or 'none'}")
    log(f"renewables coverage: "
        f"{panel['Renewables total'].notna().sum() if 'Renewables total' in panel else 0} "
        f"of {len(panel)} hours")

    end = panel.index.max() + pd.Timedelta(hours=1)
    test_start = end - pd.Timedelta(weeks=args.test_weeks)
    train_start = pd.Timestamp(args.train_start, tz=F.TZ)

    train_origins = F.origin_grid(train_start, test_start)
    test_origins = F.origin_grid(test_start, end)
    log(f"train origins: {len(train_origins)} ({train_origins[0][0]} .. "
        f"{train_origins[-1][0]}), test origins: {len(test_origins)}")

    df_train = F.build_frame(panel, train_origins)
    df_test = F.build_frame(panel, test_origins)
    df_train = df_train.dropna(subset=["y"])
    log(f"train rows: {len(df_train)}, test rows: {len(df_test)}")

    wanted = [m.strip() for m in args.models.split(",") if m.strip()]
    summaries = []

    # ------------------------------------------------------------ naive models
    for name, col in [("naive24", "p_lag24"), ("naive168", "p_lag168")]:
        if name not in wanted:
            continue
        t0 = time.time()
        pred = df_test[["origin", "target", "step", "lead_days", "y"]].copy()
        pred["y_pred"] = df_test[col]
        r = summarize(name, pred, time.time() - t0)
        summaries.append(r)
        pred.to_csv(OUT / f"predictions_{name}.csv", index=False)
        metrics_by_step(pred.dropna()).to_csv(OUT / f"metrics_by_step_{name}.csv", index=False)
        log(f"{name}: MAE={r['MAE']:.2f} RMSE={r['RMSE']:.2f} "
            f"(neg hours MAE {r['MAE_neg_hours']:.1f}, n={r['n_neg_hours']})")

    # ------------------------------------------------------------------ lgbm
    if "lgbm" in wanted:
        import lightgbm as lgb
        t0 = time.time()
        cols = [c for c in F.FEATURES + renew_feats if c in df_train.columns]
        # validation slice: last 6 weeks of the training origins
        cut = df_train["origin"].max() - pd.Timedelta(weeks=6)
        tr, va = df_train[df_train["origin"] <= cut], df_train[df_train["origin"] > cut]
        params = dict(objective="regression_l1", metric="mae", learning_rate=0.05,
                      num_leaves=63, min_child_samples=20, subsample=0.9,
                      subsample_freq=1, colsample_bytree=0.9, reg_lambda=1.0,
                      verbose=-1, random_state=7)
        ds_tr = lgb.Dataset(tr[cols], label=tr["y"])
        ds_va = lgb.Dataset(va[cols], label=va["y"], reference=ds_tr)
        model = lgb.train(params, ds_tr, num_boost_round=2000, valid_sets=[ds_va],
                          callbacks=[lgb.early_stopping(100, verbose=False),
                                     lgb.log_evaluation(0)])
        pred = df_test[["origin", "target", "step", "lead_days", "y"]].copy()
        pred["y_pred"] = model.predict(df_test[cols], num_iteration=model.best_iteration)
        mname = "lgbm" + (f"_{args.tag}" if args.tag else "")
        r = summarize(mname, pred, time.time() - t0)
        r["best_iter"] = int(model.best_iteration)
        r["n_features"] = len(cols)
        summaries.append(r)
        pred.to_csv(OUT / f"predictions_{mname}.csv", index=False)
        metrics_by_step(pred.dropna()).to_csv(OUT / f"metrics_by_step_{mname}.csv", index=False)
        imp = pd.DataFrame({"feature": cols,
                            "gain": model.feature_importance("gain")}) \
            .sort_values("gain", ascending=False)
        imp.to_csv(OUT / f"feature_importance_{mname}.csv", index=False)
        log(f"{mname}: MAE={r['MAE']:.2f} RMSE={r['RMSE']:.2f} "
            f"(neg hours MAE {r['MAE_neg_hours']:.1f}, n={r['n_neg_hours']}) "
            f"best_iter={model.best_iteration}")
        log("top features: " + ", ".join(imp["feature"].head(8)))

    # --------------------------------------------------------------- sarimax
    if "sarimax" in wanted:
        import sarimax_model as S  # local module, imported lazily
        t0 = time.time()
        pred = S.forecast_grid(panel, test_origins)
        r = summarize("sarimax", pred, time.time() - t0)
        summaries.append(r)
        pred.to_csv(OUT / "predictions_sarimax.csv", index=False)
        metrics_by_step(pred.dropna()).to_csv(OUT / "metrics_by_step_sarimax.csv", index=False)
        log(f"sarimax: MAE={r['MAE']:.2f} RMSE={r['RMSE']:.2f}")

    if summaries:
        s = pd.DataFrame(summaries)
        path = OUT / "model_summary.csv"
        if path.exists():
            old = pd.read_csv(path)
            old = old[~old["model"].isin(s["model"])]
            s = pd.concat([old, s], ignore_index=True)
        s = s.dropna(axis=1, how="all").sort_values("MAE")
        s.to_csv(path, index=False)
        log("\n" + s.round(2).to_string(index=False))
        log(f"\nsaved {path} (total {time.time() - t_all:.0f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
