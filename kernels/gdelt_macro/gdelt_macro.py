"""GDELT macro/geopolitical events pull for the Stock project (runs on Kaggle).

Queries gdelt-bq.gdeltv2.events via Kaggle's free BigQuery quota:
India-related events + major global conflict/coercion events, 2021 -> present.
Single query (one table scan), split by year locally.
DATEADDED gives 15-minute resolution timestamps for IST bar alignment.
Output: /kaggle/working/gdelt_macro_{year}.csv
"""
import pandas as pd
from google.cloud import bigquery

client = bigquery.Client()

QUERY = """
SELECT
  SQLDATE, DATEADDED, EventCode, EventBaseCode, EventRootCode, QuadClass,
  GoldsteinScale, NumMentions, NumSources, NumArticles, AvgTone,
  Actor1Name, Actor2Name, Actor1CountryCode, Actor2CountryCode,
  ActionGeo_CountryCode, ActionGeo_FullName, SOURCEURL
FROM `gdelt-bq.gdeltv2.events`
WHERE SQLDATE >= 20210101
  AND (
    ActionGeo_CountryCode = 'IN'
    OR Actor1CountryCode = 'IN'
    OR Actor2CountryCode = 'IN'
    OR (EventRootCode IN ('14','17','18','19','20') AND NumMentions >= 10)
  )
"""

df = client.query(QUERY).to_dataframe()
print("total rows:", len(df), flush=True)
df["_year"] = df["SQLDATE"] // 10000
for year, g in df.groupby("_year"):
    out = f"/kaggle/working/gdelt_macro_{year}.csv"
    g.drop(columns="_year").to_csv(out, index=False)
    print(year, len(g), "rows ->", out, flush=True)

print("DONE", flush=True)