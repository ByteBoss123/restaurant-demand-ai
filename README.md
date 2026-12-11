# Restaurant Demand Forecasting & AI Operations Assistant

Portfolio project using the historical Recruit Restaurant Visitor Forecasting dataset, Azure Data Factory, ADLS Gen2, LightGBM, MLflow, FastAPI and a Microsoft Foundry-hosted GPT-4.1-mini model. Independent portfolio demonstration, not a Little Caesars production system.

## Results

| Metric | Result |
|---|---:|
| Historical visit records | 252,108 |
| Azure copy rows (visits, reservations, metadata) | 345,315 |
| Listed successful ADF runs | 3/3 |
| Mean pipeline duration | 58.4 seconds |
| Forecast coverage | 829 restaurants, 39 days |
| Held-out LightGBM RMSLE | 0.521 vs. 0.551 baseline |
| Relative RMSLE reduction | 5.43% |
| Offline assistant tests (deterministic stand-in) | 50/50 |
| Live Azure assistant evaluation (original suite) | 49/50 (98%) |

The live evaluation tested forecast lookups, staffing, missing staffing ratios, unsupported dates and unknown stores. See [live results](evidence/live_evaluation_summary.json), [offline results](evidence/offline_summary.json) and [ADF evidence](evidence/adf_summary.json). The staffing regression used the correct tool and returned both counts; the stricter label matcher still reported a false negative. No new full-suite score is claimed.

## Architecture and deployment scope

Historical CSVs -> Azure Data Factory -> ADLS Gen2 Parquet. Local Python LightGBM forecasting -> saved forecast table -> local forecast service / FastAPI and tool-enabled assistant -> live Azure GPT-4.1-mini. The ADF pipeline and LLM endpoint were exercised on Azure; the forecast service is local, not cloud-hosted. Fabric and Databricks code and Bicep are reference implementation templates, not verified live deployments. The daily trigger was stopped to avoid recurring costs. The original template may enable a daily trigger; review it before deployment.

## Reproduce

1. Obtain the source data under the [Kaggle competition rules](https://www.kaggle.com/c/recruit-restaurant-visitor-forecasting); see `scripts/get_data.md`.
2. Create a Python virtual environment and install `requirements.txt`. From the repository root set `PYTHONPATH=src` (PowerShell: `$env:PYTHONPATH = "src"`) and run `python -m rda.train`.
3. Run `python assistant/evaluate.py build` to generate the evaluation cases from your local forecast parquet. To run the v1 live evaluator, export your generated `artifacts/forecast.parquet` to `tableau/forecast_next_39_days.csv` with pandas first. Set `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_DEPLOYMENT` and `AZURE_OPENAI_API_KEY` in your local environment; do not commit credentials. Run `python assistant/live_evaluate.py` (billable model calls).
4. Run `python -m pytest -q tests`. Tests needing generated forecast artifacts skip until those artifacts exist.

This public snapshot intentionally excludes competition data, row-level forecast exports, full evaluation traces, credentials and cloud account identifiers. The reported historical metrics are aggregate evidence; reproducing them requires the authorized data and model artifacts. Offline verification script requires saved backtest and forecast exports, which are not distributed here.
