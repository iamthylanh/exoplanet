#1. Khởi tạo Spark, đọc dữ liệu từ HDFS
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType

spark = SparkSession.builder \
    .appName("ExoplanetProcessing") \
    .master("local[*]") \
    .config("spark.driver.memory", "6g") \
    .config("spark.sql.shuffle.partitions", "8") \
    .getOrCreate()

# Đọc bảng danh mục KOI
koi = spark.read.csv("hdfs://localhost:9000/exoplanet/raw/catalog/koi_catalog.csv",
                      header=True, inferSchema=True)
print("KOI catalog:", koi.count(), "dòng")
koi.printSchema()

#2. Đọc toàn bộ 997 light curve, gắn kepid từ tên file
lc = spark.read.csv("hdfs://localhost:9000/exoplanet/raw/lightcurves/*.csv",
                     header=True, inferSchema=True)

# Lấy kepid từ tên file (KIC_1717528.csv -> 1717528)
lc = lc.withColumn("source_file", F.input_file_name())
lc = lc.withColumn("kepid", 
    F.regexp_extract(F.col("source_file"), r"KIC_(\d+)\.csv", 1).cast("int"))

print("Light curve raw:", lc.count(), "dòng")
lc.select("kepid", "time", "flux").show(5)

lc.printSchema()

# 3. Làm sạch dữ liệu
important_cols = ["kepid", "koi_disposition", "koi_period", "koi_duration",
                   "koi_depth", "koi_prad", "koi_teq", "koi_steff"]
koi_clean = koi.dropDuplicates(["kepid"]).dropna(subset=important_cols)
print("KOI sau khi làm sạch:", koi_clean.count(), "dòng (trước:", koi.count(), ")")

# Light curve: lọc theo quality flag (0 = tốt) và loại thiếu pdcsap_flux
lc_valid = lc.filter((F.col("quality") == 0)) \
             .dropna(subset=["time", "pdcsap_flux", "pdcsap_flux_err"])
print("Sau lọc quality + thiếu:", lc_valid.count(), "dòng (trước:", lc.count(), ")")

# Loại outlier bằng 3-sigma clipping trên pdcsap_flux, theo từng kepid
stats = lc_valid.groupBy("kepid").agg(
    F.mean("pdcsap_flux").alias("flux_mean"),
    F.stddev("pdcsap_flux").alias("flux_std")
)
lc_joined = lc_valid.join(stats, on="kepid", how="left")
lc_clean = lc_joined.filter(
    F.abs(F.col("pdcsap_flux") - F.col("flux_mean")) <= 3 * F.col("flux_std")
).drop("flux_mean", "flux_std")
print("Sau lọc outlier:", lc_clean.count(), "dòng")

# 4. Trích xuất đặc trưng
lc_features = lc_clean.groupBy("kepid").agg(
    F.mean("pdcsap_flux").alias("flux_mean"),
    F.stddev("pdcsap_flux").alias("flux_std"),
    F.min("pdcsap_flux").alias("flux_min"),
    F.max("pdcsap_flux").alias("flux_max"),
    (F.max("pdcsap_flux") - F.min("pdcsap_flux")).alias("flux_range"),
    F.mean("pdcsap_flux_err").alias("flux_err_mean"),
    F.count("pdcsap_flux").alias("num_points")
)
lc_features = lc_features.withColumn(
    "snr", F.col("flux_range") / F.col("flux_err_mean")
)
lc_features.show(5)

# 5. Ghép đặc trưng với bảng danh mục
final_df = koi_clean.join(lc_features, on="kepid", how="inner")
print("Tập dữ liệu cuối cùng:", final_df.count(), "dòng")
final_df.show(5)

# 6. Thống kê mô tả
final_df.groupBy("koi_disposition").count().show()
final_df.select("koi_period", "koi_depth", "flux_std", "snr").describe().show()

# 7. Ghi kết quả lên HDFS
final_df.write.mode("overwrite").parquet("hdfs://localhost:9000/exoplanet/processed/features")
print("Đã ghi dữ liệu đã xử lý lên HDFS.")
input("Nhấn Enter để thoát (xem Spark UI tại http://localhost:4040 trong lúc chờ)...")
spark.stop()