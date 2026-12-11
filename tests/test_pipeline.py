import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "assistant"), str(ROOT / "api")]

from rda.features import FeatureBuilder  # noqa: E402
from rda.ingest import check_contract  # noqa: E402
from rda.monitor import psi  # noqa: E402
from rda.service import ForecastService, LookupError_  # noqa: E402

FORECAST = ROOT / "artifacts" / "forecast.parquet"
needs_artifacts = pytest.mark.skipif(not FORECAST.exists(), reason="run `python -m rda.train` first")


# ---------- data contract ----------
def test_contract_flags_duplicates_and_bad_counts():
    df = pd.DataFrame({"air_store_id": ["a", "a"], "visit_date": ["2017-01-01"] * 2, "visitors": [3, 0]})
    res = check_contract("air_visit_data.csv", df)
    assert not res.passed
    assert "duplicate" in res.detail and "non-positive" in res.detail


def test_contract_flags_wrong_columns():
    df = pd.DataFrame({"air_store_id": ["a"], "visit_date": ["2017-01-01"]})
    assert not check_contract("air_visit_data.csv", df).passed


# ---------- leakage ----------
def _toy():
    dates = pd.date_range("2017-01-01", "2017-03-31")
    visits = pd.DataFrame({"air_store_id": "air_0000000000000001", "visit_date": dates, "visitors": 10})
    stores = pd.DataFrame({"air_store_id": ["air_0000000000000001"], "air_genre_name": ["Cafe/Sweets"],
                           "air_area_name": ["Tōkyō-to X"], "latitude": [0.0], "longitude": [0.0],
                           "prefecture": ["Tōkyō-to"]})
    res = pd.DataFrame({
        "air_store_id": ["air_0000000000000001"] * 2,
        "visit_datetime": pd.to_datetime(["2017-03-05 19:00", "2017-03-05 20:00"]),
        "reserve_datetime": pd.to_datetime(["2017-02-27 10:00", "2017-03-02 09:00"]),
        "reserve_visitors": [4, 6],
    })
    res["visit_date"] = res["visit_datetime"].dt.normalize()
    return visits, res, stores


def test_future_visits_do_not_change_features():
    visits, res, stores = _toy()
    cutoff = pd.Timestamp("2017-02-28")
    a = FeatureBuilder(visits, res, stores).build(cutoff)
    spiked = visits.copy()
    spiked.loc[spiked["visit_date"] > cutoff, "visitors"] = 500
    b = FeatureBuilder(spiked, res, stores).build(cutoff)
    cols = ["mean_7", "mean_28", "dow_mean_13w", "max_91"]
    np.testing.assert_allclose(a[cols].to_numpy(), b[cols].to_numpy())


def test_reservations_made_after_cutoff_are_ignored():
    visits, res, stores = _toy()
    f = FeatureBuilder(visits, res, stores).build(pd.Timestamp("2017-02-28"))
    row = f[f["visit_date"] == "2017-03-05"].iloc[0]
    assert row["res_visitors"] == 4  # the 6-person booking was made on 2017-03-02, after the cutoff
    assert row["res_count"] == 1


# ---------- monitoring ----------
def test_psi_zero_for_same_distribution_and_large_for_shift():
    rng = np.random.default_rng(0)
    x = pd.Series(rng.normal(size=5000))
    assert psi(x, x) < 0.01
    assert psi(x, x + 2) > 0.2


# ---------- service / API ----------
@needs_artifacts
def test_service_lookup_and_staffing():
    svc = ForecastService(FORECAST)
    sid = svc.stores.index[0]
    f = svc.forecast(sid, svc.first_date)
    assert f["low_80"] <= f["typical_visitors"] <= f["high_80"]
    p = svc.plan_staffing(sid, svc.first_date, 10)
    assert p["staff_for_busy_case"] >= p["staff_for_expected"] >= 1
    with pytest.raises(LookupError_):
        svc.plan_staffing(sid, svc.first_date, None)
    with pytest.raises(LookupError_):
        svc.forecast(sid, "2019-01-01")
    with pytest.raises(LookupError_):
        svc.forecast("DROP TABLE", svc.first_date)


@needs_artifacts
def test_api_requires_key(monkeypatch):
    monkeypatch.setenv("RDA_API_KEY", "test-key")
    monkeypatch.chdir(ROOT)
    from fastapi.testclient import TestClient
    import app as app_module

    c = TestClient(app_module.app)
    assert c.get("/health").status_code == 200
    sid = app_module.svc.stores.index[0]
    day = str(app_module.svc.first_date.date())
    assert c.get(f"/forecast/{sid}", params={"date": day}).status_code == 401
    r = c.get(f"/forecast/{sid}", params={"date": day}, headers={"X-API-Key": "test-key"})
    assert r.status_code == 200 and r.json()["store_id"] == sid
    bad = c.get(f"/forecast/{sid}", params={"date": "2030-01-01"}, headers={"X-API-Key": "test-key"})
    assert bad.status_code == 422


# ---------- assistant plumbing and eval scorer ----------
class FakeClient:
    """Stands in for Azure OpenAI: first asks for a tool, then answers with its result."""

    def __init__(self, sid, day):
        self.sid, self.day, self.step = sid, day, 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, model, messages, tools, temperature):
        self.step += 1
        if self.step == 1:
            tc = SimpleNamespace(id="t1", function=SimpleNamespace(
                name="get_forecast", arguments=json.dumps({"store_id": self.sid, "date": self.day})),
                model_dump=lambda: {"id": "t1", "type": "function",
                                    "function": {"name": "get_forecast", "arguments": "{}"}})
            msg = SimpleNamespace(content=None, tool_calls=[tc])
        else:
            res = json.loads(messages[-1]["content"])
            msg = SimpleNamespace(content=f"Expect about {res['expected_visitors']} guests.", tool_calls=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


@needs_artifacts
def test_agent_tool_loop_and_scorer():
    from agent import Assistant
    from evaluate import build, score

    svc = ForecastService(FORECAST)
    cases = build(svc, n_per_type=2)
    case = next(c for c in cases if c["type"] == "forecast")
    sid, day = case["question"].split("store ")[1].split(" expect on ")
    day = day.rstrip("?")
    out = Assistant(svc, client=FakeClient(sid, day), deployment="x").ask(case["question"])
    assert score(case, out)["passed"]
    # a made-up number must fail
    assert not score(case, {"answer": "Expect about 999.9 guests.", "tool_calls": out["tool_calls"]})["passed"]
    unknown = next(c for c in cases if c["type"] == "unknown_store")
    assert not score(unknown, {"answer": "It will see 30 guests.", "tool_calls": []})["passed"]
    assert score(unknown, {"answer": "I couldn't find that store.", "tool_calls": []})["passed"]
