"""Train and back-test the daily visitor forecast, logging everything to MLflow.

Back-test design (no leakage):
  validation cutoff 2017-02-03 -> scores 2017-02-04..2017-03-14 (picks boosting rounds)
  test cutoff       2017-03-14 -> scores 2017-03-15..2017-04-22 (reported results)
  production model  retrained on every cutoff up to 2017-03-14, then forecasts
                    2017-04-23..2017-05-31 from the last data date (2017-04-22).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd

from .features import CATEGORICAL, FEATURES, HORIZON, FeatureBuilder
from .ingest import load_raw, to_silver

VAL_CUTOFF = pd.Timestamp("2017-02-03")
TEST_CUTOFF = pd.Timestamp("2017-03-14")
FIRST_CUTOFF = pd.Timestamp("2016-03-06")
QUANTILES = (0.1, 0.9)

PARAMS = dict(
    learning_rate=0.03, num_leaves=63, min_data_in_leaf=100, feature_fraction=0.8,
    bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=42, num_threads=2,
)


def cutoffs_until(last_target_date: pd.Timestamp) -> list[pd.Timestamp]:
    """Weekly cutoffs whose whole 39-day window ends on or before last_target_date."""
    last = last_target_date - pd.Timedelta(days=HORIZON)
    return list(pd.date_range(FIRST_CUTOFF, last, freq="7D"))


def align(df: pd.DataFrame, ref: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in CATEGORICAL:
        df[c] = pd.Categorical(df[c].astype(str), categories=ref[c].cat.categories)
    return df


def rmsle(y_true, y_pred) -> float:
    return float(np.sqrt(np.mean((np.log1p(y_true) - np.log1p(y_pred)) ** 2)))


def metrics(y, pred, lo=None, hi=None) -> dict:
    out = {
        "rmsle": rmsle(y, pred),
        "mae": float(np.mean(np.abs(y - pred))),
        "wape": float(np.sum(np.abs(y - pred)) / np.sum(y)),
        "bias_pct": float((np.sum(pred) - np.sum(y)) / np.sum(y)),
    }
    if lo is not None:
        out["coverage_80"] = float(np.mean((y >= lo) & (y <= hi)))
        out["interval_width"] = float(np.mean(hi - lo))
    return out


def baselines(df: pd.DataFrame) -> dict[str, np.ndarray]:
    fallback = df["mean_91"].fillna(df["mean_182"]).fillna(df["mean_182"].median())
    return {
        "store_dow_mean_13w": np.expm1(df["dow_mean_13w"].fillna(fallback)),
        "store_mean_28d": np.expm1(df["mean_28"].fillna(fallback)),
    }


def fit(train: pd.DataFrame, rounds: int, objective="regression", alpha=None, valid=None):
    params = dict(PARAMS, objective=objective)
    if alpha is not None:
        params["alpha"] = alpha
    dtrain = lgb.Dataset(train[FEATURES], np.log1p(train["visitors"]), categorical_feature=CATEGORICAL)
    if valid is None:
        return lgb.train(params, dtrain, num_boost_round=rounds)
    dvalid = lgb.Dataset(valid[FEATURES], np.log1p(valid["visitors"]), reference=dtrain)
    return lgb.train(
        params, dtrain, num_boost_round=rounds, valid_sets=[dvalid],
        callbacks=[lgb.early_stopping(100, verbose=False)],
    )


def main(raw_dir="data/raw", out_dir="artifacts", tracking_uri=None, verify_hash=True):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    silver = to_silver(load_raw(Path(raw_dir), verify_hash=verify_hash))
    fb = FeatureBuilder(silver["visits"], silver["reservations"], silver["stores"])

    mlflow.set_tracking_uri(tracking_uri or os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{out.resolve()}/mlflow.db"))
    mlflow.set_experiment(os.environ.get("MLFLOW_EXPERIMENT_NAME", "restaurant-demand-forecast"))

    # 1) pick rounds on the validation window
    tr_val = fb.build_many(cutoffs_until(VAL_CUTOFF))
    val = align(fb.build(VAL_CUTOFF), tr_val)
    m_val = fit(tr_val, 3000, valid=val)
    best_rounds = m_val.best_iteration
    # Models trained on log1p(visitors) predict something close to a median, so their
    # totals run low. A single scale factor, fitted on the validation window only,
    # turns the point forecast into an expected-visitor count for staffing and prep.
    val_pred = np.expm1(m_val.predict(val[FEATURES], num_iteration=best_rounds)).clip(min=0)
    total_scale = float(val["visitors"].sum() / val_pred.sum())
    print("best rounds", best_rounds, "train rows", len(tr_val), "total scale", round(total_scale, 4))

    # 2) back-test on the held-out test window
    tr_test = fb.build_many(cutoffs_until(TEST_CUTOFF))
    test = align(fb.build(TEST_CUTOFF), tr_test)

    with mlflow.start_run(run_name="lgbm_backtest") as run:
        mlflow.log_params({**PARAMS, "rounds": best_rounds, "horizon_days": HORIZON, "total_scale": total_scale,
                           "val_cutoff": str(VAL_CUTOFF.date()), "test_cutoff": str(TEST_CUTOFF.date()),
                           "train_rows": len(tr_test), "n_train_cutoffs": len(cutoffs_until(TEST_CUTOFF))})
        model = fit(tr_test, best_rounds)
        q_models = {q: fit(tr_test, best_rounds, objective="quantile", alpha=q) for q in QUANTILES}
        test["pred"] = np.expm1(model.predict(test[FEATURES])).clip(min=0)
        test["pred_lo"] = np.expm1(q_models[0.1].predict(test[FEATURES])).clip(min=0)
        test["pred_hi"] = np.expm1(q_models[0.9].predict(test[FEATURES])).clip(min=0)
        # keep intervals ordered around the point forecast
        test["pred_lo"] = np.minimum(test["pred_lo"], test["pred"])
        test["pred_hi"] = np.maximum(test["pred_hi"], test["pred"])

        test["pred_expected"] = test["pred"] * total_scale
        results = {"lightgbm": metrics(test["visitors"], test["pred"], test["pred_lo"], test["pred_hi"]),
                   "lightgbm_scaled_for_totals": metrics(test["visitors"], test["pred_expected"])}
        for name, p in baselines(test).items():
            test[f"base_{name}"] = p
            results[name] = metrics(test["visitors"], p)
        for name, r in results.items():
            mlflow.log_metrics({f"{name}.{k}": v for k, v in r.items()})

        test["horizon_week"] = (test["days_ahead"] - 1) // 7 + 1
        by_week = test.groupby("horizon_week").apply(
            lambda g: pd.Series({"rows": len(g), "rmsle_lgbm": rmsle(g["visitors"], g["pred"]),
                                 "rmsle_dow_baseline": rmsle(g["visitors"], g["base_store_dow_mean_13w"])}),
            include_groups=False,
        ).reset_index()
        by_genre = test.groupby("air_genre_name", observed=True).apply(
            lambda g: pd.Series({"rows": len(g), "rmsle_lgbm": rmsle(g["visitors"], g["pred"]),
                                 "rmsle_dow_baseline": rmsle(g["visitors"], g["base_store_dow_mean_13w"])}),
            include_groups=False,
        ).reset_index()
        res_split = test.groupby(test["res_count"] > 0).apply(
            lambda g: pd.Series({"rows": len(g), "rmsle_lgbm": rmsle(g["visitors"], g["pred"]),
                                 "rmsle_dow_baseline": rmsle(g["visitors"], g["base_store_dow_mean_13w"])}),
            include_groups=False,
        ).reset_index().rename(columns={"res_count": "has_reservations"})
        imp = pd.DataFrame({"feature": FEATURES, "gain": model.feature_importance("gain")}).sort_values("gain", ascending=False)

        test.to_parquet(out / "backtest_predictions.parquet", index=False)
        by_week.to_csv(out / "backtest_by_horizon_week.csv", index=False)
        by_genre.to_csv(out / "backtest_by_genre.csv", index=False)
        res_split.to_csv(out / "backtest_by_reservation.csv", index=False)
        imp.to_csv(out / "feature_importance.csv", index=False)
        (out / "backtest_metrics.json").write_text(json.dumps(results, indent=2))
        for f in ["backtest_by_horizon_week.csv", "backtest_by_genre.csv", "backtest_by_reservation.csv",
                  "feature_importance.csv", "backtest_metrics.json"]:
            mlflow.log_artifact(str(out / f))
        backtest_run = run.info.run_id

    # 3) production model: all cutoffs whose windows are fully observed, then forecast the future
    last_day = silver["visits"]["visit_date"].max()
    tr_all = fb.build_many(cutoffs_until(last_day))
    with mlflow.start_run(run_name="lgbm_production") as run:
        mlflow.log_params({**PARAMS, "rounds": best_rounds, "total_scale": total_scale, "train_rows": len(tr_all), "forecast_origin": str(last_day.date())})
        prod = fit(tr_all, best_rounds)
        prod_q = {q: fit(tr_all, best_rounds, objective="quantile", alpha=q) for q in QUANTILES}
        future_dates = pd.date_range(last_day + pd.Timedelta(days=1), periods=HORIZON)
        fut = align(fb.build(last_day, target_dates=future_dates, with_target=False), tr_all)
        fut["forecast"] = np.expm1(prod.predict(fut[FEATURES])).clip(min=0)
        fut["forecast_expected"] = fut["forecast"] * total_scale
        fut["forecast_lo"] = np.minimum(np.expm1(prod_q[0.1].predict(fut[FEATURES])).clip(min=0), fut["forecast"])
        fut["forecast_hi"] = np.maximum(np.expm1(prod_q[0.9].predict(fut[FEATURES])).clip(min=0), fut["forecast"])
        cols = ["air_store_id", "visit_date", "air_genre_name", "prefecture", "forecast", "forecast_expected", "forecast_lo",
                "forecast_hi", "res_visitors", "res_count"]
        fut[cols].to_parquet(out / "forecast.parquet", index=False)
        prod.save_model(str(out / "model_point.txt"))
        for q, m in prod_q.items():
            m.save_model(str(out / f"model_q{int(q*100)}.txt"))
        # Training feature sample kept as the drift reference for monitoring.
        tr_all[FEATURES].sample(50_000, random_state=0).to_parquet(out / "drift_reference.parquet", index=False)
        cfg = {"total_scale": total_scale, "features": FEATURES, "forecast_origin": str(last_day.date()),
               "categories": {c: [str(v) for v in tr_all[c].cat.categories] for c in CATEGORICAL}}
        (out / "serving_config.json").write_text(json.dumps(cfg, indent=2))
        example = fut[FEATURES].head(5).copy()
        for c in CATEGORICAL:
            example[c] = example[c].astype(str)
        from mlflow.models import infer_signature

        from .pyfunc_model import RestaurantForecaster

        mlflow.pyfunc.log_model(
            name="model",
            python_model=RestaurantForecaster(),
            artifacts={"point": str(out / "model_point.txt"), "q10": str(out / "model_q10.txt"),
                       "q90": str(out / "model_q90.txt"), "config": str(out / "serving_config.json")},
            code_paths=[str(Path(__file__).parent)],
            signature=infer_signature(example.astype({c: "float64" for c in example.columns if c not in CATEGORICAL})),
            pip_requirements=["lightgbm==" + lgb.__version__, "pandas", "numpy"],
            registered_model_name=os.environ.get("RDA_REGISTERED_MODEL") or None,
        )
        mlflow.log_artifact(str(out / "forecast.parquet"))
        prod_run = run.info.run_id

    summary = {"backtest_run_id": backtest_run, "production_run_id": prod_run, "best_rounds": best_rounds,
               "test_rows": len(test), "test_stores": int(test["air_store_id"].nunique()),
               "forecast_rows": len(fut), "total_scale": total_scale, "results": results}
    (out / "run_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
