# Databricks notebook source
# MAGIC %md
# MAGIC # Train and register the restaurant demand model on Databricks
# MAGIC
# MAGIC Works on **Databricks Free Edition** (serverless). Setup once:
# MAGIC 1. **Workspace → Create → Git folder**, URL of this repo.
# MAGIC 2. **Catalog → workspace → Create schema** `rda`, then **Create volume** `raw` in it.
# MAGIC 3. Upload `air_visit_data.csv`, `air_reserve.csv`, `air_store_info.csv` to `/Volumes/workspace/rda/raw/`.
# MAGIC 4. Open this notebook from the Git folder and Run all.
# MAGIC
# MAGIC It runs the same `rda.train` code as the laptop run: MLflow tracking goes to the workspace,
# MAGIC and the production model is registered in Unity Catalog as `workspace.rda.restaurant_demand_forecaster`.

# COMMAND ----------

# MAGIC %pip install -q lightgbm==4.7.0 holidays
# MAGIC %restart_python

# COMMAND ----------

import os
import sys

# The notebook runs from <git folder>/databricks, so the package is one level up.
repo_root = os.path.abspath(os.path.join(os.getcwd(), ".."))
sys.path.insert(0, os.path.join(repo_root, "src"))

user = spark.sql("SELECT current_user()").first()[0]
os.environ["MLFLOW_EXPERIMENT_NAME"] = f"/Users/{user}/restaurant-demand-forecast"
os.environ["RDA_REGISTERED_MODEL"] = "workspace.rda.restaurant_demand_forecaster"

import mlflow

mlflow.set_registry_uri("databricks-uc")

# COMMAND ----------

from rda import train

summary = train.main(raw_dir="/Volumes/workspace/rda/raw", out_dir="/tmp/rda_artifacts", tracking_uri="databricks")
summary["results"]

# COMMAND ----------

# MAGIC %md
# MAGIC ## Check the registered model loads and predicts

# COMMAND ----------

import pandas as pd
from mlflow import MlflowClient

client = MlflowClient(registry_uri="databricks-uc")
latest = max(client.search_model_versions("name='workspace.rda.restaurant_demand_forecaster'"), key=lambda v: int(v.version))
model = mlflow.pyfunc.load_model(f"models:/workspace.rda.restaurant_demand_forecaster/{latest.version}")

sample = pd.read_parquet("/tmp/rda_artifacts/drift_reference.parquet").head(5)
for c in ["air_genre_name", "prefecture", "dow"]:
    sample[c] = sample[c].astype(str)
sample = sample.astype({c: "float64" for c in sample.columns if c not in ["air_genre_name", "prefecture", "dow"]})
display(model.predict(sample))

# COMMAND ----------

# Save the forecast table to Unity Catalog for SQL / Tableau access
fc = pd.read_parquet("/tmp/rda_artifacts/forecast.parquet")
fc["air_genre_name"] = fc["air_genre_name"].astype(str)
fc["prefecture"] = fc["prefecture"].astype(str)
spark.createDataFrame(fc).write.mode("overwrite").saveAsTable("workspace.rda.store_forecast")
display(spark.sql("SELECT COUNT(*) AS rows, MIN(visit_date) AS first_day, MAX(visit_date) AS last_day FROM workspace.rda.store_forecast"))
