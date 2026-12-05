# bench_latency_fast.py  -  đo độ trễ SAU cải tiến (suy luận theo lô + cache)
# Chạy từ D:\BigData\bigdata_exoplanet:  python bench_latency_fast.py
import os
import time
import json
import statistics
from pyspark.sql import SparkSession
from pyspark.ml import PipelineModel
from pyspark.ml.classification import OneVsRestModel
from pyspark.ml.functions import vector_to_array

HDFS = "hdfs://localhost:9000/exoplanet"
LOCAL_MODEL = os.path.join(os.getcwd(), "models", "gbt_ovr")
FEATURE_COLS = [
    "koi_period", "koi_duration", "koi_depth", "koi_prad",
    "koi_teq", "koi_insol", "koi_steff", "koi_slogg", "koi_srad",
    "flux_mean", "flux_std", "flux_range", "flux_err_mean", "snr", "num_points",
    "radius_ratio", "log_depth_ratio", "log_star_density", "log_dur_ratio",
    "rel_flux_std", "rel_flux_range", "rel_flux_err", "depth_to_scatter",
]

spark = (SparkSession.builder.appName("bench_latency_fast").master("local[*]")
         .config("spark.driver.memory", "4g").getOrCreate())
spark.sparkContext.setLogLevel("WARN")
res = {"engine": "latency_fast"}

model = PipelineModel.load(LOCAL_MODEL)
data = spark.read.parquet(f"{HDFS}/processed/features_enriched").toPandas()
res["n_stars"] = len(data)

# --- Tính trước toàn bộ dự đoán (làm 1 lần khi dashboard khởi động) ---
t0 = time.perf_counter()
labels = model.stages[0].labels
cols = ["kepid", "koi_disposition"] + FEATURE_COLS
pdf = data[cols].copy()
for c in FEATURE_COLS:
    pdf[c] = pdf[c].astype(float)
feats = spark.createDataFrame(pdf)
for stage in model.stages[:-1]:
    feats = stage.transform(feats)
feats = feats.cache()
last = model.stages[-1]
merged = None
for i, m in enumerate(last.models):
    part = (m.transform(feats)
            .select("kepid", vector_to_array("probability")[1].alias(f"s{i}")).toPandas())
    merged = part if merged is None else merged.merge(part, on="kepid")
cache = {}
for _, r in merged.iterrows():
    sc = [float(r[f"s{i}"]) for i in range(len(last.models))]
    tot = sum(sc) or 1.0
    cache[int(r["kepid"])] = (labels, [s / tot for s in sc])
res["t_precompute_s"] = round(time.perf_counter() - t0, 2)
res["n_cached"] = len(cache)

# --- Độ trễ mỗi lần người dùng bấm nút (tra từ điển) ---
ids = list(data["kepid"].astype(int).sample(1000, replace=True, random_state=42))
lat = []
for k in ids:
    t0 = time.perf_counter()
    _ = cache[k]
    lat.append((time.perf_counter() - t0) * 1000)
lat.sort()
res["lookup_mean_ms"] = round(statistics.mean(lat), 4)
res["lookup_p95_ms"] = round(lat[int(0.95 * (len(lat) - 1))], 4)

res["cpu_count"] = os.cpu_count()
res["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
with open("bench_results.jsonl", "a", encoding="utf-8") as f:
    f.write(json.dumps(res, ensure_ascii=False) + "\n")
print(json.dumps(res, ensure_ascii=False, indent=2))
spark.stop()