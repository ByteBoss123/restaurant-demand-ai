"""Store-manager assistant on Azure AI Foundry (Azure OpenAI chat model + tools).

The model never states a visitor or staffing number on its own: it must call a
tool, and the tools read the stored forecast. Auth uses Microsoft Entra ID
(DefaultAzureCredential) so no API key sits in code or config; AZURE_OPENAI_API_KEY
is only a fallback for local testing.

Env:
  AZURE_OPENAI_ENDPOINT    https://<foundry-resource>.openai.azure.com/
  AZURE_OPENAI_DEPLOYMENT  name of the model deployment in the Foundry project
  AZURE_OPENAI_API_VERSION default 2024-10-21
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from rda.service import ForecastService, LookupError_

SYSTEM = """You help restaurant managers plan for upcoming days using a visitor forecast.
Rules:
- Get every visitor or staffing number from a tool. Never estimate one yourself.
- Report expected visitors and the 80% range (low_80 to high_80). Mention known reservations if above zero.
- Staffing needs covers_per_staff from the manager. If they did not give it, ask for it and do not guess.
- For ANY staffing request with a supplied covers-per-staff ratio, always call plan_staffing with that ratio, store and date. Never substitute get_forecast or perform staffing arithmetic yourself. If successful, report both counts with the exact labels "Expected staffing: N" and "Busy-case staffing: N", using staff_for_expected and staff_for_busy_case from the tool. Do not invent values.
- If a tool returns an error (unknown store, date outside the forecast), say so plainly.
- Keep answers to 2-4 sentences."""

TOOLS = [
    {"type": "function", "function": {
        "name": "get_forecast",
        "description": "Forecast visitors for one store on one date.",
        "parameters": {"type": "object", "properties": {
            "store_id": {"type": "string", "description": "e.g. air_0f0cdeee6c9bf3d7"},
            "date": {"type": "string", "description": "YYYY-MM-DD"}},
            "required": ["store_id", "date"]}}},
    {"type": "function", "function": {
        "name": "get_forecast_range",
        "description": "Daily forecasts for one store between two dates (max 39 days).",
        "parameters": {"type": "object", "properties": {
            "store_id": {"type": "string"}, "start": {"type": "string"}, "end": {"type": "string"}},
            "required": ["store_id", "start", "end"]}}},
    {"type": "function", "function": {
        "name": "plan_staffing",
        "description": "Staff needed on a date, given the manager's covers (guests) per staff member.",
        "parameters": {"type": "object", "properties": {
            "store_id": {"type": "string"}, "date": {"type": "string"},
            "covers_per_staff": {"type": "number"}},
            "required": ["store_id", "date", "covers_per_staff"]}}},
    {"type": "function", "function": {
        "name": "list_stores",
        "description": "List store ids, optionally by genre (e.g. Izakaya) or prefecture (e.g. Tōkyō-to).",
        "parameters": {"type": "object", "properties": {
            "genre": {"type": "string"}, "prefecture": {"type": "string"}, "limit": {"type": "integer"}}}}},
]


def make_client():
    from openai import AzureOpenAI

    endpoint = os.environ["AZURE_OPENAI_ENDPOINT"]
    version = os.environ.get("AZURE_OPENAI_API_VERSION", "2024-10-21")
    if os.environ.get("AZURE_OPENAI_API_KEY"):
        return AzureOpenAI(azure_endpoint=endpoint, api_key=os.environ["AZURE_OPENAI_API_KEY"], api_version=version)
    from azure.identity import DefaultAzureCredential, get_bearer_token_provider

    token = get_bearer_token_provider(DefaultAzureCredential(), "https://cognitiveservices.azure.com/.default")
    return AzureOpenAI(azure_endpoint=endpoint, azure_ad_token_provider=token, api_version=version)


class Assistant:
    def __init__(self, service: ForecastService, client=None, deployment: str | None = None, max_steps: int = 5):
        self.svc = service
        self.client = client or make_client()
        self.deployment = deployment or os.environ["AZURE_OPENAI_DEPLOYMENT"]
        self.max_steps = max_steps

    def call_tool(self, name: str, args: dict):
        fns = {
            "get_forecast": lambda a: self.svc.forecast(a["store_id"], a["date"]),
            "get_forecast_range": lambda a: self.svc.forecast_range(a["store_id"], a["start"], a["end"]),
            "plan_staffing": lambda a: self.svc.plan_staffing(a["store_id"], a["date"], a.get("covers_per_staff")),
            "list_stores": lambda a: self.svc.list_stores(a.get("genre"), a.get("prefecture"), a.get("limit", 20)),
        }
        if name not in fns:
            return {"error": f"unknown tool {name}"}
        try:
            return fns[name](args)
        except (LookupError_, KeyError, TypeError, ValueError) as e:
            return {"error": str(e)}

    def ask(self, question: str) -> dict:
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
        trace = []
        for _ in range(self.max_steps):
            resp = self.client.chat.completions.create(
                model=self.deployment, messages=messages, tools=TOOLS, temperature=0,
            )
            msg = resp.choices[0].message
            if not msg.tool_calls:
                return {"answer": msg.content or "", "tool_calls": trace}
            messages.append({"role": "assistant", "content": msg.content,
                             "tool_calls": [tc.model_dump() for tc in msg.tool_calls]})
            for tc in msg.tool_calls:
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                result = self.call_tool(tc.function.name, args)
                trace.append({"name": tc.function.name, "args": args, "result": result})
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": json.dumps(result, default=str)})
        return {"answer": "I could not finish that request.", "tool_calls": trace}


if __name__ == "__main__":
    import sys

    a = Assistant(ForecastService(Path(os.environ.get("RDA_FORECAST_PATH", "artifacts/forecast.parquet"))))
    print(json.dumps(a.ask(" ".join(sys.argv[1:]) or "How busy will air_ba937bf13d40fb24 be on 2017-04-28?"), indent=2, default=str))
