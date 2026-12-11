"""Build forecasting features as they would be known on a given cutoff date.

Every feature for a target date d is computed from data up to and including
the cutoff c (c < d), so a model trained on rolling cutoffs never sees the
future. Reservations count only if they were made by the end of the cutoff day.
"""
from __future__ import annotations

import holidays
import numpy as np
import pandas as pd

HORIZON = 39  # days ahead, the forecast window of the original competition
WINDOWS = (7, 28, 91, 182)

CATEGORICAL = ["air_genre_name", "prefecture", "dow"]
NUMERIC = [
    *(f"mean_{w}" for w in WINDOWS),
    *(f"median_{w}" for w in WINDOWS),
    "max_91", "std_91", "open_days_91",
    "dow_mean_13w", "dow_last_4w", "dow_count_13w",
    "days_since_first", "days_ahead",
    "is_holiday", "next_day_holiday", "prev_day_holiday", "month", "day_of_month",
    "res_visitors", "res_count", "has_res_system",
]
FEATURES = CATEGORICAL + NUMERIC


def jp_holidays(start: str, end: str) -> set[pd.Timestamp]:
    years = range(pd.Timestamp(start).year, pd.Timestamp(end).year + 1)
    return {pd.Timestamp(d) for d in holidays.Japan(years=years)}


class FeatureBuilder:
    def __init__(self, visits: pd.DataFrame, reservations: pd.DataFrame, stores: pd.DataFrame):
        self.dates = pd.date_range(visits["visit_date"].min(), visits["visit_date"].max() + pd.Timedelta(days=HORIZON))
        logv = visits.assign(y=np.log1p(visits["visitors"]))
        self.panel = (
            logv.pivot(index="air_store_id", columns="visit_date", values="y")
            .reindex(columns=self.dates)
        )
        self.store_ids = self.panel.index
        self.first_seen = visits.groupby("air_store_id")["visit_date"].min().reindex(self.store_ids)
        self.reservations = reservations
        self.stores = stores.set_index("air_store_id").reindex(self.store_ids)
        self.hol = jp_holidays(str(self.dates.min().date()), str(self.dates.max().date()))
        self.visits = visits

    def _store_stats(self, cutoff: pd.Timestamp) -> pd.DataFrame:
        hist = self.panel.loc[:, : cutoff]
        out = pd.DataFrame(index=self.store_ids)
        for w in WINDOWS:
            win = hist.iloc[:, -w:]
            out[f"mean_{w}"] = win.mean(axis=1)
            out[f"median_{w}"] = win.median(axis=1)
        win91 = hist.iloc[:, -91:]
        out["max_91"] = win91.max(axis=1)
        out["std_91"] = win91.std(axis=1)
        out["open_days_91"] = win91.notna().sum(axis=1)
        out["days_since_first"] = (cutoff - self.first_seen).dt.days
        return out

    def _dow_stats(self, cutoff: pd.Timestamp) -> pd.DataFrame:
        hist = self.panel.loc[:, : cutoff].iloc[:, -91:]
        frames = []
        for dow in range(7):
            cols = [c for c in hist.columns if c.dayofweek == dow]
            sub = hist[cols]
            frames.append(pd.DataFrame({
                "air_store_id": self.store_ids,
                "dow": dow,
                "dow_mean_13w": sub.mean(axis=1).values,
                "dow_last_4w": sub.iloc[:, -4:].mean(axis=1).values,
                "dow_count_13w": sub.notna().sum(axis=1).values,
            }))
        return pd.concat(frames, ignore_index=True)

    def _reservation_feats(self, cutoff: pd.Timestamp) -> tuple[pd.DataFrame, pd.Series]:
        known = self.reservations[self.reservations["reserve_datetime"] < cutoff + pd.Timedelta(days=1)]
        has_sys = pd.Series(1, index=known["air_store_id"].unique()).reindex(self.store_ids, fill_value=0)
        fut = known[(known["visit_date"] > cutoff) & (known["visit_date"] <= cutoff + pd.Timedelta(days=HORIZON))]
        agg = (
            fut.groupby(["air_store_id", "visit_date"])["reserve_visitors"]
            .agg(res_visitors="sum", res_count="count")
            .reset_index()
        )
        return agg, has_sys

    def build(self, cutoff, target_dates=None, store_ids=None, with_target=True) -> pd.DataFrame:
        """Rows for (store, date) pairs after `cutoff`.

        with_target=True keeps only days the store was open (observed visits);
        otherwise rows are generated for `target_dates` x `store_ids`.
        """
        cutoff = pd.Timestamp(cutoff)
        end = cutoff + pd.Timedelta(days=HORIZON)
        if with_target:
            rows = self.visits[(self.visits["visit_date"] > cutoff) & (self.visits["visit_date"] <= end)]
            rows = rows[["air_store_id", "visit_date", "visitors"]].copy()
        else:
            target_dates = pd.to_datetime(pd.Index(target_dates))
            ids = store_ids if store_ids is not None else self.store_ids
            rows = pd.MultiIndex.from_product([ids, target_dates], names=["air_store_id", "visit_date"]).to_frame(index=False)
        # Only stores with some history before the cutoff can be forecast.
        seen = self.first_seen[self.first_seen <= cutoff].index
        rows = rows[rows["air_store_id"].isin(seen)]

        rows["cutoff"] = cutoff
        rows["days_ahead"] = (rows["visit_date"] - cutoff).dt.days
        rows["dow"] = rows["visit_date"].dt.dayofweek
        rows["month"] = rows["visit_date"].dt.month
        rows["day_of_month"] = rows["visit_date"].dt.day
        rows["is_holiday"] = rows["visit_date"].isin(self.hol).astype(int)
        rows["next_day_holiday"] = (rows["visit_date"] + pd.Timedelta(days=1)).isin(self.hol).astype(int)
        rows["prev_day_holiday"] = (rows["visit_date"] - pd.Timedelta(days=1)).isin(self.hol).astype(int)

        rows = rows.merge(self._store_stats(cutoff), left_on="air_store_id", right_index=True, how="left")
        rows = rows.merge(self._dow_stats(cutoff), on=["air_store_id", "dow"], how="left")
        res, has_sys = self._reservation_feats(cutoff)
        rows = rows.merge(res, on=["air_store_id", "visit_date"], how="left")
        rows[["res_visitors", "res_count"]] = rows[["res_visitors", "res_count"]].fillna(0)
        rows["has_res_system"] = rows["air_store_id"].map(has_sys).fillna(0).astype(int)
        rows = rows.merge(
            self.stores[["air_genre_name", "prefecture"]], left_on="air_store_id", right_index=True, how="left"
        )
        for c in ["air_genre_name", "prefecture"]:
            rows[c] = rows[c].astype("category")
        rows["dow"] = rows["dow"].astype("category")
        return rows.reset_index(drop=True)

    def build_many(self, cutoffs) -> pd.DataFrame:
        df = pd.concat([self.build(c) for c in cutoffs], ignore_index=True)
        for c in ["air_genre_name", "prefecture", "dow"]:
            df[c] = df[c].astype(str).astype("category")
        return df
