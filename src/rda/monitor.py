"""Drift and accuracy monitoring.

- Feature drift: Population Stability Index (PSI) between the training reference
  sample and the features used for the latest forecast. PSI > 0.2 raises an alert.
- Accuracy: weekly RMSLE of the back-test against the simple store/day-of-week
  baseline. A week where the model is no better than the baseline raises an alert.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .features import NUMERIC

PSI_ALERT = 0.2
PSI_WATCH = 0.1
# Features that move with the calendar by design. Their PSI is reported but
# marked "expected" instead of raising an alert.
TIME_INDEXED = {"month", "day_of_month", "days_since_first"}


def psi(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    ref = reference.dropna().to_numpy(dtype=float)
    cur = current.dropna().to_numpy(dtype=float)
    if len(ref) == 0 or len(cur) == 0:
        return float("nan")
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:  # near-constant feature: compare share of the main value instead
        v = edges[0]
        p, q = np.mean(ref == v), np.mean(cur == v)
        p, q = np.clip([p, 1 - p], 1e-4, None), np.clip([q, 1 - q], 1e-4, None)
        return float(np.sum((q - p) * np.log(q / p)))
    edges[0], edges[-1] = -np.inf, np.inf
    p = np.histogram(ref, edges)[0] / len(ref)
    q = np.histogram(cur, edges)[0] / len(cur)
    p, q = np.clip(p, 1e-4, None), np.clip(q, 1e-4, None)
    return float(np.sum((q - p) * np.log(q / p)))


def drift_report(reference: pd.DataFrame, current: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for f in NUMERIC:
        if f in reference and f in current:
            v = psi(reference[f], current[f])
            status = "alert" if v > PSI_ALERT else "watch" if v > PSI_WATCH else "ok"
            if f in TIME_INDEXED and status != "ok":
                status = "expected"
            rows.append({"feature": f, "psi": round(v, 4), "status": status})
    return pd.DataFrame(rows).sort_values("psi", ascending=False)


def accuracy_report(backtest: pd.DataFrame) -> pd.DataFrame:
    from .train import rmsle

    bt = backtest.copy()
    bt["week_start"] = bt["visit_date"] - pd.to_timedelta(bt["visit_date"].dt.dayofweek, unit="D")
    rep = bt.groupby("week_start").apply(
        lambda g: pd.Series({
            "rows": len(g),
            "rmsle_model": rmsle(g["visitors"], g["pred"]),
            "rmsle_baseline": rmsle(g["visitors"], g["base_store_dow_mean_13w"]),
            "coverage_80": float(np.mean((g["visitors"] >= g["pred_lo"]) & (g["visitors"] <= g["pred_hi"]))),
        }),
        include_groups=False,
    ).reset_index()
    rep["status"] = np.where(rep["rmsle_model"] >= rep["rmsle_baseline"], "alert", "ok")
    return rep


def main(artifacts="artifacts"):
    from .features import FeatureBuilder
    from .ingest import load_raw, to_silver
    from .train import align

    a = Path(artifacts)
    ref = pd.read_parquet(a / "drift_reference.parquet")
    silver = to_silver(load_raw(Path("data/raw")))
    fb = FeatureBuilder(silver["visits"], silver["reservations"], silver["stores"])
    origin = silver["visits"]["visit_date"].max()
    cur = fb.build(origin, target_dates=pd.date_range(origin + pd.Timedelta(days=1), periods=39), with_target=False)
    drift = drift_report(ref, cur)
    acc = accuracy_report(pd.read_parquet(a / "backtest_predictions.parquet"))
    drift.to_csv(a / "monitor_drift.csv", index=False)
    acc.to_csv(a / "monitor_accuracy_weekly.csv", index=False)
    summary = {
        "drift_alerts": drift.loc[drift["status"] == "alert", "feature"].tolist(),
        "drift_watch": drift.loc[drift["status"] == "watch", "feature"].tolist(),
        "accuracy_alert_weeks": acc.loc[acc["status"] == "alert", "week_start"].dt.date.astype(str).tolist(),
    }
    (a / "monitor_summary.json").write_text(json.dumps(summary, indent=2))
    print(drift.to_string(index=False))
    print(acc.to_string(index=False))
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
