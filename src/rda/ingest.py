"""Load the raw Recruit restaurant files, check them against a data contract,
and write clean (silver) parquet tables.

The same checks run in the Fabric and Databricks notebooks, so a file that
fails here fails there too.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

# SHA-256 of the original Kaggle files. air_visit_data.csv was matched against
# a second, unrelated GitHub copy of the competition data (Git LFS pointer oid).
EXPECTED_SHA256 = {
    "air_visit_data.csv": "6bbf58c94337cd60e483da9a1a7b214bb8f10ad8e39354ec75922b8fb406ab07",
}

CONTRACTS = {
    "air_visit_data.csv": {
        "columns": ["air_store_id", "visit_date", "visitors"],
        "not_null": ["air_store_id", "visit_date", "visitors"],
        "unique_key": ["air_store_id", "visit_date"],
        "min_rows": 250_000,
    },
    "air_reserve.csv": {
        "columns": ["air_store_id", "visit_datetime", "reserve_datetime", "reserve_visitors"],
        "not_null": ["air_store_id", "visit_datetime", "reserve_datetime", "reserve_visitors"],
        "unique_key": None,
        "min_rows": 90_000,
    },
    "air_store_info.csv": {
        "columns": ["air_store_id", "air_genre_name", "air_area_name", "latitude", "longitude"],
        "not_null": ["air_store_id", "air_genre_name", "air_area_name"],
        "unique_key": ["air_store_id"],
        "min_rows": 800,
    },
}


class ContractError(ValueError):
    pass


@dataclass
class CheckResult:
    file: str
    rows: int
    passed: bool
    detail: str


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_contract(name: str, df: pd.DataFrame) -> CheckResult:
    c = CONTRACTS[name]
    problems = []
    if list(df.columns) != c["columns"]:
        problems.append(f"columns {list(df.columns)} != {c['columns']}")
    else:
        nulls = df[c["not_null"]].isna().sum()
        if nulls.any():
            problems.append(f"nulls: {nulls[nulls > 0].to_dict()}")
        if c["unique_key"] and df.duplicated(c["unique_key"]).any():
            problems.append(f"duplicate keys on {c['unique_key']}")
    if len(df) < c["min_rows"]:
        problems.append(f"{len(df)} rows < {c['min_rows']}")
    if name == "air_visit_data.csv" and "visitors" in df and (df["visitors"] <= 0).any():
        problems.append("non-positive visitor counts")
    if name == "air_reserve.csv" and "reserve_visitors" in df and (df["reserve_visitors"] <= 0).any():
        problems.append("non-positive reservation counts")
    return CheckResult(name, len(df), not problems, "; ".join(problems) or "ok")


def load_raw(raw_dir: Path, verify_hash: bool = True) -> dict[str, pd.DataFrame]:
    raw_dir = Path(raw_dir)
    out = {}
    for name in CONTRACTS:
        path = raw_dir / name
        if verify_hash and name in EXPECTED_SHA256 and sha256(path) != EXPECTED_SHA256[name]:
            raise ContractError(f"{name}: checksum does not match the original competition file")
        df = pd.read_csv(path)
        res = check_contract(name, df)
        if not res.passed:
            raise ContractError(f"{name}: {res.detail}")
        out[name] = df
    return out


def to_silver(raw: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    visits = raw["air_visit_data.csv"].copy()
    visits["visit_date"] = pd.to_datetime(visits["visit_date"])

    res = raw["air_reserve.csv"].copy()
    res["visit_datetime"] = pd.to_datetime(res["visit_datetime"])
    res["reserve_datetime"] = pd.to_datetime(res["reserve_datetime"])
    res["visit_date"] = res["visit_datetime"].dt.normalize()
    # A reservation logged after the visit time is a data error; drop it.
    res = res[res["reserve_datetime"] <= res["visit_datetime"]]

    stores = raw["air_store_info.csv"].copy()
    stores["prefecture"] = stores["air_area_name"].str.split(" ").str[0]
    return {"visits": visits, "reservations": res, "stores": stores}


def write_silver(silver: dict[str, pd.DataFrame], out_dir: Path) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, df in silver.items():
        df.to_parquet(out_dir / f"{name}.parquet", index=False)


if __name__ == "__main__":
    import sys

    raw_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "data/raw")
    raw = load_raw(raw_dir)
    for name, df in raw.items():
        print(check_contract(name, df))
    write_silver(to_silver(raw), Path("data/silver"))
