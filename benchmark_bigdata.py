# benchmark_bigdata.py  -  đo hiệu năng pipeline xử lý light curve
# Chạy từ D:\BigData\bigdata_exoplanet:
#   python benchmark_bigdata.py 1            (Spark local[1])
#   python benchmark_bigdata.py 2 | 4 | 8
#   python benchmark_bigdata.py "*"          (Spark local[*] = dùng hết core)
#   python benchmark_bigdata.py pandas D:\BigData\bigdata_exoplanet\lightcurves 200
# Mỗi lần chạy ghi thêm 1 dòng vào bench_results.jsonl
import sys
import os
import time
import json
import glob

mode = sys.argv[1] if len(sys.argv) > 1 else "*"
HDFS = "hdfs://localhost:9000/exoplanet"
OUT = "bench_results.jsonl"


def save(res):
    res["cpu_count"] = os.cpu_count()
    res["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(json.dumps(res, ensure_ascii=False) + "\n")
    print(json.dumps(res, ensure_ascii=False, indent=2))


# ----------------------------------------------------------------- pandas (máy đơn)
if mode == "pandas":
    import pandas as pd

    lc_dir = sys.argv[2]
    n_files = int(sys.argv[3]) if len(sys.argv) > 3 else 200
    files = sorted(glob.glob(os.path.join(lc_dir, "KIC_*.csv")))[:n_files]
    if not files:
        raise SystemExit(f"Không thấy file KIC_*.csv trong {lc_dir}")

    t0 = time.time()
    rows_raw = rows_valid = 0
    for p in files:
        d = pd.read_csv(p, usecols=["time", "quality", "pdcsap_flux", "pdcsap_flux_err"])
        rows_raw += len(d)
        d = d[d["quality"] == 0].dropna(subset=["time", "pdcsap_flux", "pdcsap_flux_err"])
        rows_valid += len(d)
        m, s = d["pdcsap_flux"].mean(), d["pdcsap_flux"].std()
        d = d[(d["pdcsap_flux"] - m).abs() <= 3 * s]
        _ = (d["pdcsap_flux"].mean(), d["pdcsap_flux"].std(),
             d["pdcsap_flux"].max() - d["pdcsap_flux"].min(),
             d["pdcsap_flux_err"].mean(), len(d))
    secs = time.time() - t0
    save({
        "engine": "pandas", "files": len(files), "rows_raw": rows_raw,
        "rows_after_quality": rows_valid, "seconds": round(secs, 2),
        "rows_per_sec": int(rows_raw / secs),
        "est_seconds_all_4210_files": round(secs / len(files) * 4210, 1),
    })
    sys.exit(0)

# ----------------------------------------------------------------- Spark
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = (SparkSession.builder.appName(f"bench_{mode}").master(f"local[{mode}]")
         .config("spark.driver.memory", "6g")
         .config("spark.sql.shuffle.partitions", "8")
         .getOrCreate())
spark.sparkContext.setLogLevel("WARN")
res = {"engine": "spark", "cores": mode}

# 1) Đọc + suy luận schema (inferSchema phải quét dữ liệu một lượt)
t0 = time.time()
lc = spark.read.csv(f"{HDFS}/raw/lightcurves/*.csv", header=True, inferSchema=True)
res["t_read_infer_schema_s"] = round(time.time() - t0, 2)
lc = lc.withColumn("kepid", F.regexp_extract(F.input_file_name(), r"KIC_(\d+)\.csv", 1).cast("int"))

# 2) Quét toàn bộ dữ liệu thô, đếm dòng
t0 = time.time()
res["n_raw"] = lc.count()
res["t_scan_raw_s"] = round(time.time() - t0, 2)

# 3) Toàn bộ pipeline: lọc quality + 3-sigma + gom đặc trưng (noop = chạy hết, không ghi đĩa)
valid = lc.filter(F.col("quality") == 0).dropna(subset=["time", "pdcsap_flux", "pdcsap_flux_err"])
stats = valid.groupBy("kepid").agg(F.mean("pdcsap_flux").alias("mu"),
                                   F.stddev("pdcsap_flux").alias("sd"))
clean = valid.join(stats, "kepid").filter(F.abs(F.col("pdcsap_flux") - F.col("mu")) <= 3 * F.col("sd"))
feats = clean.groupBy("kepid").agg(
    F.mean("pdcsap_flux").alias("flux_mean"),
    F.stddev("pdcsap_flux").alias("flux_std"),
    (F.max("pdcsap_flux") - F.min("pdcsap_flux")).alias("flux_range"),
    F.mean("pdcsap_flux_err").alias("flux_err_mean"),
    F.count("pdcsap_flux").alias("num_points"),
)
t0 = time.time()
feats.write.format("noop").mode("overwrite").save()
res["t_pipeline_s"] = round(time.time() - t0, 2)
res["throughput_rows_per_s"] = int(res["n_raw"] / res["t_pipeline_s"])
save(res)
spark.stop()