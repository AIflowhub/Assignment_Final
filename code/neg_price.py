"""Negative-price probability model: LightGBM classifier with isotonic calibration.

Why the evaluation is NOT the 10-week hold-out: that window (2026-09-21..11-30)
contains only 8 negative hours, far too few to estimate a rare-event probability.
Instead the classifier is validated with an expanding-window, quarter-by-quarter
rolling origin over 2024-01..2026-11 (~1,500 negatives), which is the setup the
report describes.

Per fold:
  fit     train origins before (fold_start - calibration window)
  calib   last `calib_weeks` of available training origins -> isotonic calibration
  test    origins inside the fold -> out-of-fold probabilities

Outputs
  output/neg_oof.csv              out-of-fold probabilities, one row per hour
  output/neg_metrics.csv          per-fold and pooled PR-AUC / ROC-AUC / Brier / log-loss
  output/neg_calibration.png      reliability curve before/after isotonic
  output/neg_pr_curve.png         precision-recall curve, pooled
  output/neg_thresholds.csv       precision/recall/F1 at a grid of thresholds
  output/neg_model.txt            LightGBM booster trained on all data (dashboard use)
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import features as F  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)


def log(msg: str) -> None:
    print(msg, flush=True)


def fit_fold(df: pd.DataFrame, cols: list[str], fold_start: pd.Timestamp,
             calib_weeks: int = 6):
    import lightgbm as lgb
    from sklearn.isotonic import IsotonicRegression

    calib_start = fold_start - pd.Timedelta(weeks=calib_weeks)
    fit = df[df["origin"] < calib_start]
    calib = df[(df["origin"] >= calib_start) & (df["origin"] < fold_start)]
    if len(calib) < 500 or calib["y_neg"].sum() < 20:
        calib = fit.tail(len(fit) // 5)
        fit = fit.iloc[:-len(calib)]
    params = dict(objective="binary", metric="average_precision",
                  learning_rate=0.03, num_leaves=31, min_child_samples=40,
                  subsample=0.9, subsample_freq=1, colsample_bytree=0.9,
                  reg_lambda=1.0, verbose=-1, random_state=7)
    ds = lgb.Dataset(fit[cols], label=fit["y_neg"])
    dv = lgb.Dataset(calib[cols], label=calib["y_neg"], reference=ds)
    booster = lgb.train(params, ds, num_boost_round=1200, valid_sets=[dv],
                        callbacks=[lgb.early_stopping(80, verbose=False),
                                   lgb.log_evaluation(0)])
    raw_calib = booster.predict(calib[cols], num_iteration=booster.best_iteration)
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
    iso.fit(raw_calib, calib["y_neg"].to_numpy())
    return booster, iso, len(fit), len(calib)


def main() -> int:
    from sklearn.metrics import (average_precision_score, brier_score_loss,
                                 log_loss, precision_recall_curve, roc_auc_score)

    panel = F.load_panel()
    cols = [c for c in F.FEATURES + F.renewable_features(panel)]
    log(f"panel {panel.shape}, renewable features: "
        f"{[c for c in cols if c.startswith('fc_')]}")

    all_origins = F.origin_grid(pd.Timestamp("2022-06-01", tz=F.TZ),
                               panel.index.max() + pd.Timedelta(hours=1))
    df = F.build_frame(panel, all_origins).dropna(subset=["y"])
    df["y_neg"] = (df["y"] < 0).astype(int)
    log(f"rows {len(df)}, negatives {int(df['y_neg'].sum())} "
        f"({100 * df['y_neg'].mean():.2f}%)")

    folds = [(pd.Timestamp("2024-01-01", tz=F.TZ), pd.Timestamp("2024-07-01", tz=F.TZ)),
             (pd.Timestamp("2024-07-01", tz=F.TZ), pd.Timestamp("2025-01-01", tz=F.TZ)),
             (pd.Timestamp("2025-01-01", tz=F.TZ), pd.Timestamp("2025-07-01", tz=F.TZ)),
             (pd.Timestamp("2025-07-01", tz=F.TZ), pd.Timestamp("2026-01-01", tz=F.TZ)),
             (pd.Timestamp("2026-01-01", tz=F.TZ), pd.Timestamp("2026-07-01", tz=F.TZ)),
             (pd.Timestamp("2026-07-01", tz=F.TZ), pd.Timestamp("2027-01-01", tz=F.TZ))]

    oof, rows = [], []
    for a, b in folds:
        test = df[(df["origin"] >= a) & (df["origin"] < b)]
        if test.empty:
            continue
        booster, iso, n_fit, n_cal = fit_fold(df, cols, a)
        p_raw = booster.predict(test[cols], num_iteration=booster.best_iteration)
        p_cal = iso.predict(p_raw)
        d = test[["origin", "target", "step", "hour", "y", "y_neg"]].copy()
        d["p_raw"] = p_raw
        d["p_cal"] = p_cal
        d["fold"] = f"{a:%Y-%m}"
        oof.append(d)
        rows.append({
            "fold": f"{a:%Y-%m}..{b:%Y-%m}", "n_fit": n_fit, "n_calib": n_cal,
            "n": len(d), "positives": int(d["y_neg"].sum()),
            "prevalence": float(d["y_neg"].mean()),
            "PR_AUC_raw": average_precision_score(d["y_neg"], p_raw),
            "PR_AUC_cal": average_precision_score(d["y_neg"], p_cal),
            "ROC_AUC": roc_auc_score(d["y_neg"], p_raw) if d["y_neg"].nunique() > 1 else np.nan,
            "Brier_raw": brier_score_loss(d["y_neg"], p_raw),
            "Brier_cal": brier_score_loss(d["y_neg"], p_cal),
            "logloss_cal": log_loss(d["y_neg"], np.clip(p_cal, 1e-6, 1 - 1e-6)),
        })
        log(f"fold {a:%Y-%m}: n={len(d)} pos={int(d['y_neg'].sum())} "
            f"PR-AUC={rows[-1]['PR_AUC_cal']:.3f} "
            f"ROC-AUC={rows[-1]['ROC_AUC']:.3f} Brier={rows[-1]['Brier_cal']:.4f}")

    o = pd.concat(oof, ignore_index=True)
    o.to_csv(OUT / "neg_oof.csv", index=False)
    m = pd.DataFrame(rows)
    m.to_csv(OUT / "neg_metrics.csv", index=False)

    y, p_raw, p_cal = o["y_neg"].to_numpy(), o["p_raw"].to_numpy(), o["p_cal"].to_numpy()
    pooled = {
        "n": len(o), "positives": int(y.sum()), "prevalence": float(y.mean()),
        "PR_AUC_raw": average_precision_score(y, p_raw),
        "PR_AUC_cal": average_precision_score(y, p_cal),
        "ROC_AUC": roc_auc_score(y, p_raw),
        "Brier_raw": brier_score_loss(y, p_raw),
        "Brier_cal": brier_score_loss(y, p_cal),
        "logloss_cal": log_loss(y, np.clip(p_cal, 1e-6, 1 - 1e-6)),
    }
    log("\npooled: " + ", ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                                 for k, v in pooled.items()))
    pd.DataFrame([pooled]).to_csv(OUT / "neg_metrics_pooled.csv", index=False)

    # threshold table
    thr = np.round(np.arange(0.05, 0.96, 0.05), 2)
    tab = []
    for t in thr:
        pred = p_cal >= t
        tp = int((pred & (y == 1)).sum())
        fp = int((pred & (y == 0)).sum())
        fn = int((~pred & (y == 1)).sum())
        prec = tp / (tp + fp) if tp + fp else np.nan
        rec = tp / (tp + fn) if tp + fn else np.nan
        tab.append({"threshold": t, "predicted_pos_rate": float(pred.mean()),
                    "precision": prec, "recall": rec,
                    "F1": (2 * prec * rec / (prec + rec)) if prec and rec else np.nan,
                    "hours_flagged": int(pred.sum())})
    tab = pd.DataFrame(tab)
    tab.to_csv(OUT / "neg_thresholds.csv", index=False)

    # reliability curve
    bins = np.quantile(p_cal, np.linspace(0, 1, 11))
    bins = np.unique(bins)
    grp = pd.cut(p_cal, bins, include_lowest=True)
    rel = pd.DataFrame({"p": p_cal, "y": y, "bin": grp}) \
        .groupby("bin", observed=True).agg(p_mean=("p", "mean"), y_mean=("y", "mean"),
                                           n=("y", "size")).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(5.2, 5))
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="perfect")
    ax.plot(rel["p_mean"], rel["y_mean"], "o-", color="#c0392b", label="isotonic")
    ax.set_xlabel("predicted probability")
    ax.set_ylabel("observed negative-price rate")
    ax.set_title("Calibration (out-of-fold, 2024-2026)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "neg_calibration.png")

    # PR curve
    prec, rec, _ = precision_recall_curve(y, p_cal)
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    ax.plot(rec, prec, color="#2c3e50",
            label=f"PR-AUC={pooled['PR_AUC_cal']:.3f} (baseline {y.mean():.3f})")
    ax.axhline(y.mean(), color="#c0392b", ls="--", lw=0.8, label="prevalence")
    ax.set_xlabel("recall")
    ax.set_ylabel("precision")
    ax.set_title("Negative-price detection")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "neg_pr_curve.png")

    # final model on everything, for the dashboard
    import lightgbm as lgb
    params = dict(objective="binary", learning_rate=0.03, num_leaves=31,
                  min_child_samples=40, subsample=0.9, subsample_freq=1,
                  colsample_bytree=0.9, reg_lambda=1.0, verbose=-1, random_state=7)
    booster = lgb.train(params, lgb.Dataset(df[cols], label=df["y_neg"]),
                        num_boost_round=600)
    booster.save_model(str(OUT / "neg_model.txt"))
    (OUT / "neg_model_features.json").write_text(
        pd.Series(cols).to_json(), encoding="utf-8")
    log(f"saved {OUT / 'neg_model.txt'} and metrics/plots")
    return 0


if __name__ == "__main__":
    sys.exit(main())
