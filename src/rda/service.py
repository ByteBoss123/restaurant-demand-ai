"""Forecast lookups shared by the FastAPI service and the assistant's tools.

All answers come from the stored forecast table; nothing here invents numbers.
Staffing math only runs when the caller supplies covers-per-staff, because that
ratio is a business input, not something the data contains.
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import pandas as pd

STORE_ID = re.compile(r"^air_[0-9a-f]{16}$")


class LookupError_(ValueError):
    """Bad store id or date; message is safe to show to the user."""


class ForecastService:
    def __init__(self, forecast_path: str | Path):
        path = Path(forecast_path)
        df = pd.read_csv(path) if path.suffix.lower() == ".csv" else pd.read_parquet(path)
        df["visit_date"] = pd.to_datetime(df["visit_date"])
        df["air_genre_name"] = df["air_genre_name"].astype(str)
        df["prefecture"] = df["prefecture"].astype(str)
        self.df = df.set_index(["air_store_id", "visit_date"]).sort_index()
        self.stores = df.drop_duplicates("air_store_id").set_index("air_store_id")[["air_genre_name", "prefecture"]]
        self.first_date = df["visit_date"].min()
        self.last_date = df["visit_date"].max()

    def _check(self, store_id: str, date) -> pd.Timestamp:
        if not isinstance(store_id, str) or not STORE_ID.match(store_id):
            raise LookupError_("store_id must look like air_ followed by 16 hex characters")
        if store_id not in self.stores.index:
            raise LookupError_(f"unknown store {store_id}")
        try:
            d = pd.Timestamp(date)
            if pd.isna(d) or d.tzinfo is not None:
                raise ValueError("invalid or timezone-aware date")
            d = d.normalize()
        except (ValueError, TypeError):
            raise LookupError_(f"could not read date {date!r}; use YYYY-MM-DD")
        if pd.isna(d) or d.tzinfo is not None:
            raise LookupError_("use a valid date in YYYY-MM-DD format")
        if not (self.first_date <= d <= self.last_date):
            raise LookupError_(
                f"forecasts cover {self.first_date.date()} to {self.last_date.date()} only"
            )
        return d

    def forecast(self, store_id: str, date) -> dict:
        d = self._check(store_id, date)
        r = self.df.loc[(store_id, d)]
        return {
            "store_id": store_id,
            "date": str(d.date()),
            "weekday": d.day_name(),
            "genre": r["air_genre_name"],
            "prefecture": r["prefecture"],
            "expected_visitors": round(float(r["forecast_expected"]), 1),
            "typical_visitors": round(float(r["forecast"]), 1),
            "low_80": round(float(r["forecast_lo"]), 1),
            "high_80": round(float(r["forecast_hi"]), 1),
            "reserved_visitors_known": int(r["res_visitors"]),
        }

    def forecast_range(self, store_id: str, start, end) -> list[dict]:
        s, e = self._check(store_id, start), self._check(store_id, end)
        if e < s:
            raise LookupError_("end date is before start date")
        if (e - s).days > 38:
            raise LookupError_("ask for at most 39 days at a time")
        return [self.forecast(store_id, d) for d in pd.date_range(s, e)]

    def plan_staffing(self, store_id: str, date, covers_per_staff: float) -> dict:
        try:
            ratio = float(covers_per_staff)
        except (TypeError, ValueError):
            raise LookupError_("covers_per_staff must be a number the manager provides (1-200)")
        if not (1 <= ratio <= 200):
            raise LookupError_("covers_per_staff must be a number the manager provides (1-200)")
        f = self.forecast(store_id, date)
        return {
            **f,
            "covers_per_staff": ratio,
            "staff_for_expected": math.ceil(f["expected_visitors"] / ratio),
            "staff_for_busy_case": math.ceil(f["high_80"] / ratio),
            "note": "busy case uses the top of the 80% range",
        }

    def list_stores(self, genre: str | None = None, prefecture: str | None = None, limit: int = 20) -> list[dict]:
        s = self.stores
        if genre:
            s = s[s["air_genre_name"].str.lower() == genre.lower()]
        if prefecture:
            s = s[s["prefecture"].str.lower().str.startswith(prefecture.lower())]
        limit = max(1, min(int(limit), 50))
        return [{"store_id": i, "genre": r.air_genre_name, "prefecture": r.prefecture}
                for i, r in s.head(limit).iterrows()]
