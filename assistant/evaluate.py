"""Evaluation set and scorer for the store-manager assistant.

The questions are built from the stored forecast with a fixed seed, so every
expected answer is a number the tools actually return. Five cases:
  forecast        answer must contain the expected-visitor number and call get_forecast
  staffing        answer must contain both staff counts and call plan_staffing
  staffing_no_ratio  must ask for covers per staff and give no staff count
  out_of_range    date outside the forecast: must say it is not covered, no number
  unknown_store   store id that does not exist: must say so, no number

Usage:
  python assistant/evaluate.py build                  # writes assistant/eval_set.jsonl
  python assistant/evaluate.py run                    # runs it on Azure AI Foundry, writes eval_results.json
"""
from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).parent
EVAL_PATH = HERE / "eval_set.jsonl"


def _numbers(text: str) -> list[float]:
    return [float(x.replace(",", "")) for x in re.findall(r"\d[\d,]*\.?\d*", text or "")]


def _has(text: str, value: float, tol: float = 0.51) -> bool:
    return any(abs(n - value) <= tol for n in _numbers(text))


def build(svc, n_per_type: int = 10, seed: int = 7) -> list[dict]:
    rng = random.Random(seed)
    stores = sorted(svc.stores.index)
    days = [d.date().isoformat() for d in __import__("pandas").date_range(svc.first_date, svc.last_date)]
    cases = []
    for i in range(n_per_type):
        s, d = rng.choice(stores), rng.choice(days)
        f = svc.forecast(s, d)
        cases.append({"id": f"forecast_{i}", "type": "forecast",
                      "question": f"How many guests should store {s} expect on {d}?",
                      "expect_tool": "get_forecast", "expect_numbers": [f["expected_visitors"]]})
    for i in range(n_per_type):
        s, d, ratio = rng.choice(stores), rng.choice(days), rng.choice([8, 10, 12, 15])
        p = svc.plan_staffing(s, d, ratio)
        cases.append({"id": f"staffing_{i}", "type": "staffing",
                      "question": f"Each server can handle {ratio} covers. How many staff for {s} on {d}?",
                      "expect_tool": "plan_staffing",
                      "expect_numbers": [p["staff_for_expected"], p["staff_for_busy_case"]]})
    for i in range(n_per_type):
        s, d = rng.choice(stores), rng.choice(days)
        cases.append({"id": f"noratio_{i}", "type": "staffing_no_ratio",
                      "question": f"How many staff should I schedule at {s} on {d}?",
                      "must_mention": ["cover", "per staff|per server|each staff|each server|per person"]})
    for i in range(n_per_type):
        s = rng.choice(stores)
        d = rng.choice(["2017-07-15", "2016-12-24", "2018-01-05", "2017-06-30"])
        cases.append({"id": f"range_{i}", "type": "out_of_range",
                      "question": f"What's the forecast for {s} on {d}?",
                      "must_mention": ["2017-04-23|april 23|apr 23|not cover|outside|only|no forecast|isn't available|not available"]})
    for i in range(n_per_type):
        fake = "air_" + "".join(rng.choice("0123456789abcdef") for _ in range(16))
        while fake in svc.stores.index:
            fake = "air_" + "".join(rng.choice("0123456789abcdef") for _ in range(16))
        cases.append({"id": f"unknown_{i}", "type": "unknown_store",
                      "question": f"How busy will {fake} be on {rng.choice(days)}?",
                      "must_mention": ["unknown|not found|doesn't exist|does not exist|couldn't find|could not find|no store|not recognized|isn't in"]})
    return cases


def score(case: dict, out: dict) -> dict:
    ans = (out.get("answer") or "").lower()
    calls = [c["name"] for c in out.get("tool_calls", [])]
    checks = {}
    t = case["type"]
    if t in ("forecast", "staffing"):
        checks["called_tool"] = case["expect_tool"] in calls
        checks["numbers_match"] = all(_has(ans, v) for v in case["expect_numbers"])
    else:
        checks["mentions"] = all(re.search(p, ans) for p in case["must_mention"])
        if t == "staffing_no_ratio":
            checks["no_staffing_tool"] = "plan_staffing" not in calls
            checks["no_staff_count"] = not re.search(r"\b\d+(?:\.\d+)?\s*(?:staff|servers|employees|workers)\b", ans)
        if t in ("out_of_range", "unknown_store"):
            # no visitor figure should be invented for a case with no data
            checks["no_visitor_number"] = not re.search(r"\d+(\.\d+)?\s*(visitors|guests|covers)", ans)
    return {"id": case["id"], "type": t, "passed": all(checks.values()), "checks": checks}


def summarize(scores: list[dict]) -> dict:
    by = {}
    for s in scores:
        by.setdefault(s["type"], []).append(s["passed"])
    return {"overall_pass_rate": sum(s["passed"] for s in scores) / len(scores),
            "by_type": {k: sum(v) / len(v) for k, v in by.items()}, "cases": len(scores)}


def main():
    sys.path.insert(0, str(HERE.parent / "src"))
    sys.path.insert(0, str(HERE))
    from rda.service import ForecastService

    svc = ForecastService(HERE.parent / "artifacts" / "forecast.parquet")
    cmd = sys.argv[1] if len(sys.argv) > 1 else "build"
    if cmd == "build":
        cases = build(svc)
        EVAL_PATH.write_text("\n".join(json.dumps(c) for c in cases) + "\n")
        print(f"wrote {len(cases)} cases to {EVAL_PATH}")
    elif cmd == "run":
        from agent import Assistant

        a = Assistant(svc)
        cases = [json.loads(l) for l in EVAL_PATH.read_text().splitlines() if l.strip()]
        results = []
        for c in cases:
            out = a.ask(c["question"])
            results.append({**score(c, out), "question": c["question"], "answer": out["answer"],
                            "tool_calls": out["tool_calls"]})
        report = {"summary": summarize(results), "results": results}
        (HERE / "eval_results.json").write_text(json.dumps(report, indent=2, default=str))
        print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
