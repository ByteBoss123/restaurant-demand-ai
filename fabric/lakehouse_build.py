# Fabric notebook source

# METADATA ********************

# META {
# META   "kernel_info": {"name": "synapse_pyspark"},
# META   "dependencies": {"lakehouse": {"default_lakehouse_name": "restaurant_demand_lh"}}
# META }

# MARKDOWN ********************

# # Restaurant demand lakehouse (Microsoft Fabric)
#
# Builds bronze, silver and gold Delta tables from the Parquet that Azure Data Factory lands in ADLS.
#
# **Setup (once):**
# 1. Create a Lakehouse named `restaurant_demand_lh` in a workspace on the Fabric trial capacity.
# 2. In the Lakehouse, **Files → New shortcut → Azure Data Lake Storage Gen2**, URL `https://<storage-account>.dfs.core.windows.net/raw`, sign in with your organizational account. Name the shortcut `adls_raw`.
# 3. Upload `artifacts/forecast.parquet` to **Files/forecast/** (the forecast the model produced).
# 4. Import this notebook, attach the Lakehouse, Run all.
#
# Tableau connects to the Lakehouse **SQL analytics endpoint** (Microsoft Fabric connector or SQL Server connector) and reads the `gold_*` tables.

# CELL ********************

from pyspark.sql import functions as F
from pyspark.sql import Window

RAW = "Files/adls_raw/recruit"
CONTRACTS = {
    "air_visit_data": {"cols": ["air_store_id", "visit_date", "visitors"], "key": ["air_store_id", "visit_date"], "min_rows": 250_000},
    "air_reserve": {"cols": ["air_store_id", "visit_datetime", "reserve_datetime", "reserve_visitors"], "key": None, "min_rows": 90_000},
    "air_store_info": {"cols": ["air_store_id", "air_genre_name", "air_area_name", "latitude", "longitude"], "key": ["air_store_id"], "min_rows": 800},
}

def latest(table):
    """Read the newest ingest_date partition Data Factory wrote for a table."""
    df = spark.read.parquet(f"{RAW}/{table}")
    newest = df.agg(F.max("ingest_date")).first()[0]
    return df.filter(F.col("ingest_date") == newest).drop("ingest_date"), newest

def check(table, df):
    c = CONTRACTS[table]
    problems = []
    if df.columns != c["cols"]:
        problems.append(f"columns {df.columns}")
    n = df.count()
    if n < c["min_rows"]:
        problems.append(f"{n} rows < {c['min_rows']}")
    nulls = df.select([F.sum(F.col(x).isNull().cast("int")).alias(x) for x in c["cols"][:3]]).first().asDict()
    if any(v for v in nulls.values()):
        problems.append(f"nulls {nulls}")
    if c["key"] and df.groupBy(c["key"]).count().filter("count > 1").limit(1).count():
        problems.append(f"duplicate {c['key']}")
    if problems:
        raise ValueError(f"{table} failed contract: {problems}")
    return n

# CELL ********************

# Bronze: newest raw load, as-is, with lineage columns
counts = {}
for t in CONTRACTS:
    df, ingest_date = latest(t)
    counts[t] = check(t, df)
    (df.withColumn("_ingest_date", F.lit(ingest_date)).withColumn("_loaded_at", F.current_timestamp())
       .write.mode("overwrite").option("overwriteSchema", "true").format("delta").saveAsTable(f"bronze_{t}"))
print(counts)

# CELL ********************

# Silver: typed, cleaned
visits = (spark.table("bronze_air_visit_data")
          .select("air_store_id", F.to_date("visit_date").alias("visit_date"), F.col("visitors").cast("int"))
          .filter("visitors > 0"))
reservations = (spark.table("bronze_air_reserve")
                .select("air_store_id",
                        F.to_timestamp("visit_datetime").alias("visit_datetime"),
                        F.to_timestamp("reserve_datetime").alias("reserve_datetime"),
                        F.col("reserve_visitors").cast("int"))
                .filter("reserve_datetime <= visit_datetime")  # booking logged after the visit = bad row
                .withColumn("visit_date", F.to_date("visit_datetime"))
                .withColumn("lead_days", F.datediff("visit_datetime", "reserve_datetime")))
stores = (spark.table("bronze_air_store_info")
          .withColumn("prefecture", F.split("air_area_name", " ").getItem(0))
          .select("air_store_id", "air_genre_name", "air_area_name", "prefecture", "latitude", "longitude"))

for name, df in {"silver_visits": visits, "silver_reservations": reservations, "silver_stores": stores}.items():
    df.write.mode("overwrite").option("overwriteSchema", "true").format("delta").saveAsTable(name)

# CELL ********************

# Gold: tables Tableau reads
daily = (spark.table("silver_visits").join(spark.table("silver_stores"), "air_store_id", "left")
         .withColumn("weekday", F.date_format("visit_date", "EEE")))
res_daily = (spark.table("silver_reservations").groupBy("air_store_id", "visit_date")
             .agg(F.sum("reserve_visitors").alias("reserved_visitors"), F.count("*").alias("reservations"),
                  F.avg("lead_days").alias("avg_lead_days")))
gold_store_daily = daily.join(res_daily, ["air_store_id", "visit_date"], "left").fillna(0, ["reserved_visitors", "reservations"])
gold_store_daily.write.mode("overwrite").option("overwriteSchema", "true").format("delta").saveAsTable("gold_store_daily")

w = Window.partitionBy("air_genre_name").orderBy("week")
gold_genre_weekly = (gold_store_daily.withColumn("week", F.date_trunc("week", "visit_date"))
                     .groupBy("air_genre_name", "week")
                     .agg(F.sum("visitors").alias("visitors"), F.countDistinct("air_store_id").alias("open_stores"))
                     .withColumn("visitors_per_store", F.col("visitors") / F.col("open_stores"))
                     .withColumn("wow_change", F.col("visitors_per_store") / F.lag("visitors_per_store").over(w) - 1))
gold_genre_weekly.write.mode("overwrite").option("overwriteSchema", "true").format("delta").saveAsTable("gold_genre_weekly")

forecast = spark.read.parquet("Files/forecast/forecast.parquet")
(forecast.withColumn("visit_date", F.to_date("visit_date"))
 .write.mode("overwrite").option("overwriteSchema", "true").format("delta").saveAsTable("gold_forecast"))

display(spark.sql("SELECT 'gold_store_daily' t, COUNT(*) n FROM gold_store_daily UNION ALL "
                  "SELECT 'gold_genre_weekly', COUNT(*) FROM gold_genre_weekly UNION ALL "
                  "SELECT 'gold_forecast', COUNT(*) FROM gold_forecast"))
