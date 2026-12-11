"""MLflow pyfunc wrapper so the forecaster can be registered (Unity Catalog needs a
signature) and served by Databricks Model Serving or Azure ML from plain JSON.

Input: the feature columns, categoricals as strings. Output: typical, expected,
low_80 and high_80 visitors per row.
"""
from __future__ import annotations

import json

import mlflow.pyfunc
import numpy as np
import pandas as pd


class RestaurantForecaster(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        import lightgbm as lgb

        self.point = lgb.Booster(model_file=context.artifacts["point"])
        self.lo = lgb.Booster(model_file=context.artifacts["q10"])
        self.hi = lgb.Booster(model_file=context.artifacts["q90"])
        cfg = json.loads(open(context.artifacts["config"]).read())
        self.features = cfg["features"]
        self.scale = cfg["total_scale"]
        self.categories = cfg["categories"]

    def _prep(self, df: pd.DataFrame) -> pd.DataFrame:
        X = df[self.features].copy()
        for c, cats in self.categories.items():
            X[c] = pd.Categorical(X[c].astype(str), categories=cats)
        return X

    def predict(self, context, model_input: pd.DataFrame, params=None) -> pd.DataFrame:
        X = self._prep(model_input)
        typical = np.expm1(self.point.predict(X)).clip(min=0)
        lo = np.minimum(np.expm1(self.lo.predict(X)).clip(min=0), typical)
        hi = np.maximum(np.expm1(self.hi.predict(X)).clip(min=0), typical)
        return pd.DataFrame({"typical": typical, "expected": typical * self.scale, "low_80": lo, "high_80": hi})
