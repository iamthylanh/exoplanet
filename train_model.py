"""
HUẤN LUYỆN & ĐÁNH GIÁ MÔ HÌNH - PHÁT HIỆN ỨNG VIÊN NGOẠI HÀNH TINH (KEPLER) - Nhóm 4
Mô hình chính: Gradient-Boosted Trees (One-vs-Rest OVR)
Mô hình đối chứng: Random Forest (5-fold CV), Decision Tree, Logistic Regression
"""

import os
import json
import math
import time
import numpy as np

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, VectorAssembler, StandardScaler
from pyspark.ml.classification import (
    RandomForestClassifier, RandomForestClassificationModel,
    GBTClassifier, OneVsRest, OneVsRestModel,
    DecisionTreeClassifier, LogisticRegression,
)
from pyspark.ml.tuning import ParamGridBuilder, CrossValidator
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.mllib.evaluation import MulticlassMetrics

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False

APP_NAME = "Exoplanet-ML-Training-Pipeline-Nhom4"
SEED = 42
TARGET_COL = "koi_disposition"
TRAIN_RATIO = 0.8
ENRICHED_PATH = os.environ.get("EXOPLANET_ENRICHED_PATH", "hdfs://localhost:9000/exoplanet/processed/features_enriched")

# ---- Bộ đặc trưng (chọn bằng biến môi trường EXOPLANET_FEATURES, mặc định v4) ----
#  v1: 9 KOI + 6 thống kê flux (bản gốc, 15 đặc trưng)
#  v4: v1 + 8 đặc trưng dẫn xuất từ cột có sẵn (23 đặc trưng) - KHÔNG cần tải/trích xuất thêm
#  v2/v3/v5: dùng thêm 9 đặc trưng transit từ extract_transit_features.py (cần EXOPLANET_DATA_PATH=.../features_v2)
KOI_FEATURES = ["koi_period", "koi_duration", "koi_depth", "koi_prad",
                "koi_teq", "koi_insol", "koi_steff", "koi_slogg", "koi_srad"]
FLUX_V1 = ["flux_mean", "flux_std", "flux_range", "flux_err_mean", "snr", "num_points"]
DERIVED = ["radius_ratio", "log_depth_ratio", "log_star_density", "log_dur_ratio",
           "rel_flux_std", "rel_flux_range", "rel_flux_err", "depth_to_scatter"]
TRANSIT = ["fold_depth_ppm", "fold_snr", "odd_even_sig", "sec_depth_ppm", "sec_snr",
           "n_transits", "depth_ratio", "rel_std_ppm", "oot_mad_ppm"]
FEATURE_SETS = {
    "v1": KOI_FEATURES + FLUX_V1,
    "v2": KOI_FEATURES + TRANSIT,
    "v3": KOI_FEATURES + FLUX_V1 + TRANSIT,
    "v4": KOI_FEATURES + FLUX_V1 + DERIVED,
    "v5": KOI_FEATURES + FLUX_V1 + DERIVED + TRANSIT,
}
FEATURE_SET = os.environ.get("EXOPLANET_FEATURES", "v4")
FEATURE_COLS = FEATURE_SETS[FEATURE_SET]
# Đặc trưng lấy từ light curve (tô màu cam trong biểu đồ)
LC_FEATURES = set(FLUX_V1) | {"rel_flux_std", "rel_flux_range", "rel_flux_err", "depth_to_scatter"} | set(TRANSIT)

# EXOPLANET_TUNE_GBT=0 -> GBT dùng tham số cố định (nhanh); mặc định 1 -> tinh chỉnh bằng CV
TUNE_GBT = os.environ.get("EXOPLANET_TUNE_GBT", "1") == "1"
GBT_CV_FOLDS = int(os.environ.get("EXOPLANET_GBT_CV_FOLDS", "3"))

GBT_NAME = "Gradient-Boosted Trees (OVR)"
RF_NAME = "Random Forest (Tuned 5-Fold CV)"
DT_NAME = "Decision Tree (Tuned 3-Fold CV)"
LR_NAME = "Multinomial Logistic Regression"


# ------------------------------------------------------------------ Cấu hình
def create_spark():
    spark = (SparkSession.builder.appName(APP_NAME).master("local[*]")
             .config("spark.driver.memory", "4g")
             .config("spark.driver.maxResultSize", "2g")
             .config("spark.sql.shuffle.partitions", "8")
             .getOrCreate())
    spark.sparkContext.setLogLevel("WARN")
    print(f"Spark {spark.version}")
    return spark


def resolve_paths():
    data_path = os.environ.get("EXOPLANET_DATA_PATH", "hdfs://localhost:9000/exoplanet/processed/features")
    model_dir = os.environ.get("EXOPLANET_MODEL_DIR", "hdfs://localhost:9000/exoplanet/models").rstrip("/")
    report_dir = os.environ.get("EXOPLANET_REPORT_DIR", os.path.join(os.getcwd(), "evaluation_reports"))
    return data_path, model_dir, report_dir


# ------------------------------------------------------------------ Dữ liệu
def add_derived_features(df):
    """Đặc trưng vật lý/chuẩn hoá tính từ các cột có sẵn (không cần dữ liệu mới).
    - radius_ratio  = Rp/R*  (Rp tính theo R_earth, R* theo R_sun)
    - log_depth_ratio = log10(độ sâu catalog / độ sâu kỳ vọng (Rp/R*)^2): lệch xa 0 -> tín hiệu không giống hành tinh
    - log_star_density = log10(mật độ sao theo đơn vị Mặt Trời) từ logg và bán kính
    - log_dur_ratio = log10(thời gian quá cảnh đo / thời gian kỳ vọng với quỹ đạo tròn, quá cảnh trực diện)
    - rel_flux_*    = thống kê flux chuẩn hoá theo độ sáng trung bình của sao (bỏ ảnh hưởng độ sáng tuyệt đối)
    - depth_to_scatter = độ sâu / độ dao động tương đối của flux"""
    R_EARTH_IN_SUN = 0.0091577
    LOG_G_SUN = 4.438                                   # log10 gia tốc trọng trường bề mặt Mặt Trời (cgs)
    d = df
    d = d.withColumn("radius_ratio", F.when(F.col("koi_srad") > 0, F.col("koi_prad") * R_EARTH_IN_SUN / F.col("koi_srad")))
    exp_depth = F.pow(F.col("radius_ratio"), 2) * 1e6
    d = d.withColumn("log_depth_ratio", F.when((exp_depth > 0) & (F.col("koi_depth") > 0), F.log10(F.col("koi_depth") / exp_depth)))
    d = d.withColumn("star_density", F.when(F.col("koi_srad") > 0, F.pow(F.lit(10.0), F.col("koi_slogg") - LOG_G_SUN) / F.col("koi_srad")))
    d = d.withColumn("log_star_density", F.when(F.col("star_density") > 0, F.log10(F.col("star_density"))))
    dur_exp = F.lit(13.0) * F.pow(F.col("koi_period") / 365.25, 1.0 / 3.0) * F.pow(F.col("star_density"), -1.0 / 3.0)
    d = d.withColumn("log_dur_ratio", F.when((dur_exp > 0) & (F.col("koi_duration") > 0), F.log10(F.col("koi_duration") / dur_exp)))
    pos = F.col("flux_mean") > 0
    d = d.withColumn("rel_flux_std", F.when(pos, F.col("flux_std") / F.col("flux_mean")))
    d = d.withColumn("rel_flux_range", F.when(pos, F.col("flux_range") / F.col("flux_mean")))
    d = d.withColumn("rel_flux_err", F.when(pos, F.col("flux_err_mean") / F.col("flux_mean")))
    d = d.withColumn("depth_to_scatter", F.when(F.col("rel_flux_std") > 0, (F.col("koi_depth") * 1e-6) / F.col("rel_flux_std")))
    return d.drop("star_density")

def load_data(spark, data_path):
    print(f"\n[1] Nạp dữ liệu: {data_path}")
    df = spark.read.parquet(data_path).dropDuplicates(["kepid"])
    total_raw = df.count()
    missing = [c for c in FEATURE_COLS if c not in DERIVED and c not in df.columns]
    if missing:
        raise SystemExit(f"Thiếu cột {missing} trong dữ liệu. Với bộ đặc trưng {FEATURE_SET} hãy dùng đúng "
                         f"EXOPLANET_DATA_PATH (bộ transit nằm ở .../processed/features_v2).")
    df = add_derived_features(df)
    df = df.dropna(subset=[TARGET_COL] + FEATURE_COLS)
    total = df.count()
    print(f"   Bộ đặc trưng: {FEATURE_SET} ({len(FEATURE_COLS)} đặc trưng)")
    print(f"   Bản ghi đọc được: {total_raw:,} | sau khi loại null/NaN: {total:,}")
    dist = {r[TARGET_COL]: r["count"] for r in df.groupBy(TARGET_COL).count().collect()}
    print("   Phân bố lớp:", {k: f"{v} ({v / total * 100:.1f}%)" for k, v in dist.items()})
    return df, total_raw, total, dist


def stratified_split(df, ratio=TRAIN_RATIO, seed=SEED):
    """Chia phân tầng theo nhãn bằng sampleBy."""
    labels = [r[TARGET_COL] for r in df.select(TARGET_COL).distinct().collect()]
    train = df.sampleBy(TARGET_COL, fractions={l: ratio for l in labels}, seed=seed).cache()
    test = df.join(train.select("kepid"), on="kepid", how="left_anti").cache()
    return train, test


def add_class_weights(train_df, test_df):
    """Tính trọng số nghịch đảo trên train_df để tránh Data Leakage."""
    counts = {r[TARGET_COL]: r["count"] for r in train_df.groupBy(TARGET_COL).count().collect()}
    n, k = sum(counts.values()), len(counts)
    weights = {c: float(n / (k * cnt)) for c, cnt in counts.items()}
    print("   Trọng số lớp:", {c: round(w, 4) for c, w in weights.items()})
    mapping = F.create_map([F.lit(x) for kv in weights.items() for x in kv])
    add = lambda d: d.withColumn("class_weight", mapping[F.col(TARGET_COL)])
    return add(train_df).cache(), add(test_df).cache(), weights


# ------------------------------------------------------------------ Pipeline
def make_pipeline(classifier):
    return Pipeline(stages=[
        StringIndexer(inputCol=TARGET_COL, outputCol="label",
                      handleInvalid="skip", stringOrderType="alphabetAsc"),
        VectorAssembler(inputCols=FEATURE_COLS, outputCol="raw_features", handleInvalid="skip"),
        StandardScaler(inputCol="raw_features", outputCol="features", withStd=True, withMean=False),
        classifier,
    ])


def f1_evaluator():
    # Spark "f1" tương ứng weighted F1
    return MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="f1")


# ------------------------------------------------------------------ Huấn luyện
def warn_if_edge(best_params, grid_values):
    """Cảnh báo khi giá trị tối ưu nằm ở biên lưới -> giá trị tốt hơn có thể nằm ngoài lưới."""
    for k, vals in grid_values.items():
        v = best_params.get(k)
        if v is not None and len(vals) > 1 and (v == min(vals) or v == max(vals)):
            side = "nhỏ nhất" if v == min(vals) else "lớn nhất"
            print(f"   ⚠️ {k}={v} là giá trị {side} của lưới {vals} -> nên mở rộng lưới theo hướng đó")


def train_gbt_ovr(train_df):
    """GBT One-vs-Rest. Mặc định tinh chỉnh bằng CV (EXOPLANET_TUNE_GBT=0 để dùng tham số cố định)."""
    print("\n[2a] Huấn luyện GBT One-vs-Rest" + (f" ({GBT_CV_FOLDS}-fold CV)" if TUNE_GBT else ""))
    t0 = time.time()
    gbt = GBTClassifier(labelCol="label", featuresCol="features", weightCol="class_weight",
                        maxIter=30, maxDepth=5, stepSize=0.1, subsamplingRate=0.8, seed=SEED)
    ovr = OneVsRest(classifier=gbt, labelCol="label", featuresCol="features", weightCol="class_weight")
    pipeline = make_pipeline(ovr)
    if not TUNE_GBT:
        model = pipeline.fit(train_df)
        secs = time.time() - t0
        params = {"maxIter": 30, "maxDepth": 5, "stepSize": 0.1, "subsamplingRate": 0.8}
        print(f"   Hoàn tất trong: {secs:.1f}s | Tham số: {params}")
        return model, secs, params, None
    grid_values = {"maxIter": [30, 60], "maxDepth": [3, 5, 7]}
    grid = (ParamGridBuilder()
            .addGrid(gbt.maxIter, grid_values["maxIter"])
            .addGrid(gbt.maxDepth, grid_values["maxDepth"])
            .build())
    cv = CrossValidator(estimator=pipeline, estimatorParamMaps=grid, evaluator=f1_evaluator(),
                        numFolds=GBT_CV_FOLDS, seed=SEED, parallelism=1)   # parallelism=1: ổn định socket trên Windows
    cv_model = cv.fit(train_df)
    idx = int(np.argmax(cv_model.avgMetrics))
    params = {p.name: v for p, v in grid[idx].items()}
    params.update({"stepSize": 0.1, "subsamplingRate": 0.8})
    secs = time.time() - t0
    cv_f1 = float(max(cv_model.avgMetrics))
    print(f"   Siêu tham số tốt nhất: {params} | CV weighted F1 = {cv_f1:.4f} | {secs:.1f}s")
    warn_if_edge(params, grid_values)
    return cv_model.bestModel, secs, params, cv_f1


def train_random_forest(train_df):
    """Huấn luyện Random Forest kết hợp 5-Fold Cross Validation."""
    print("\n[2b] Huấn luyện Random Forest (5-fold CV)")
    t0 = time.time()
    rf = RandomForestClassifier(
        labelCol="label",
        featuresCol="features",
        weightCol="class_weight",
        seed=SEED
    )
    rf_grid_values = {"numTrees": [150, 300], "maxDepth": [10, 14, 18]}
    grid = (ParamGridBuilder()
            .addGrid(rf.numTrees, rf_grid_values["numTrees"])
            .addGrid(rf.maxDepth, rf_grid_values["maxDepth"])
            .build())
    cv = CrossValidator(
        estimator=make_pipeline(rf),
        estimatorParamMaps=grid,
        evaluator=f1_evaluator(),
        numFolds=5,
        seed=SEED,
        parallelism=1  # Chạy tuần tự 1 worker để đảm bảo ổn định socket trên Windows
    )
    cv_model = cv.fit(train_df)
    best = cv_model.bestModel
    best_idx = int(np.argmax(cv_model.avgMetrics))
    best_params = {p.name: v for p, v in grid[best_idx].items()}
    secs = time.time() - t0
    print(f"   Siêu tham số tốt nhất: {best_params} | CV weighted F1 = {max(cv_model.avgMetrics):.4f} | {secs:.1f}s")
    warn_if_edge(best_params, rf_grid_values)
    return best, secs, best_params, float(max(cv_model.avgMetrics))


def train_baselines(train_df):
    """Decision Tree & Logistic Regression, mỗi mô hình tinh chỉnh bằng 3-fold CV."""
    print("\n[2c] Huấn luyện Decision Tree & Logistic Regression (3-fold CV)")

    # --- Decision Tree ---
    t0 = time.time()
    dt = DecisionTreeClassifier(labelCol="label", featuresCol="features",
                                weightCol="class_weight", impurity="gini", seed=SEED)
    dt_grid = ParamGridBuilder().addGrid(dt.maxDepth, [4, 6, 8, 10]).build()
    dt_cv = CrossValidator(estimator=make_pipeline(dt), estimatorParamMaps=dt_grid,
                           evaluator=f1_evaluator(), numFolds=3, seed=SEED,
                           parallelism=1).fit(train_df)
    dt_idx = int(np.argmax(dt_cv.avgMetrics))
    dt_params = {p.name: v for p, v in dt_grid[dt_idx].items()}
    dt_params["impurity"] = "gini"
    dt_secs = time.time() - t0
    print(f"   DT tốt nhất: {dt_params} | CV F1 = {max(dt_cv.avgMetrics):.4f}")

    # --- Logistic Regression ---
    t0 = time.time()
    lr = LogisticRegression(labelCol="label", featuresCol="features", weightCol="class_weight",
                            family="multinomial", maxIter=100, elasticNetParam=0.0)
    lr_grid = ParamGridBuilder().addGrid(lr.regParam, [0.001, 0.01, 0.1]).build()
    lr_cv = CrossValidator(estimator=make_pipeline(lr), estimatorParamMaps=lr_grid,
                           evaluator=f1_evaluator(), numFolds=3, seed=SEED,
                           parallelism=1).fit(train_df)
    lr_idx = int(np.argmax(lr_cv.avgMetrics))
    lr_params = {p.name: v for p, v in lr_grid[lr_idx].items()}
    lr_params.update({"maxIter": 100, "elasticNetParam": 0.0})
    lr_secs = time.time() - t0
    print(f"   LR tốt nhất: {lr_params} | CV F1 = {max(lr_cv.avgMetrics):.4f}")

    return (dt_cv.bestModel, dt_secs, dt_params, float(max(dt_cv.avgMetrics)),
            lr_cv.bestModel, lr_secs, lr_params, float(max(lr_cv.avgMetrics)))


# ------------------------------------------------------------------ Đánh giá
def evaluate_model(model, test_df, name, train_secs, extra=None):
    preds = model.transform(test_df).cache()
    n_test = preds.count()
    metric = lambda m: MulticlassClassificationEvaluator(
        labelCol="label", predictionCol="prediction", metricName=m).evaluate(preds)
    acc, f1 = metric("accuracy"), metric("f1")
    prec, rec = metric("weightedPrecision"), metric("weightedRecall")

    labels = model.stages[0].labels
    pl = preds.select("prediction", "label").rdd.map(lambda r: (float(r[0]), float(r[1])))
    mm = MulticlassMetrics(pl)
    cm = mm.confusionMatrix().toArray()
    support = cm.sum(axis=1)
    per_class = {
        lab: {
            "precision": float(mm.precision(float(i))),
            "recall": float(mm.recall(float(i))),
            "f1": float(mm.fMeasure(float(i), 1.0)),
            "support": int(support[i])
        }
        for i, lab in enumerate(labels)
    }
    ci95 = 1.96 * math.sqrt(acc * (1 - acc) / n_test)

    print(f"\n--- {name} (n_test={n_test}) ---")
    print(f"   Accuracy {acc*100:.2f}% (±{ci95*100:.1f}%) | weighted F1 {f1:.4f} | P {prec:.4f} | R {rec:.4f}")
    print(f"   {'Lớp':<16}|{'Precision':>10}|{'Recall':>8}|{'F1':>8}|{'Support':>8}")
    for lab, m in per_class.items():
        print(f"   {lab:<16}|{m['precision']:>10.4f}|{m['recall']:>8.4f}|{m['f1']:>8.4f}|{m['support']:>8}")
    print("   Confusion matrix (thứ tự nhãn:", labels, ")")
    print(np.array(cm, dtype=int))

    res = {
        "model_name": name,
        "n_test": n_test,
        "accuracy": acc,
        "accuracy_ci95": ci95,
        "weighted_f1": f1,
        "weighted_precision": prec,
        "weighted_recall": rec,
        "labels": labels,
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
        "train_seconds": train_secs
    }
    if extra:
        res.update(extra)
    preds.unpersist()
    return res


def feature_importance(model):
    """Trích xuất độ quan trọng đặc trưng từ RF hoặc OVR-GBT."""
    last = model.stages[-1]
    if isinstance(last, RandomForestClassificationModel):
        imp = last.featureImportances.toArray()
    elif isinstance(last, OneVsRestModel):
        imp = np.mean([m.featureImportances.toArray() for m in last.models], axis=0)
    else:
        return []
    imp = imp / imp.sum() if imp.sum() > 0 else imp
    items = [{"feature": f, "importance": float(v)} for f, v in zip(FEATURE_COLS, imp)]
    return sorted(items, key=lambda x: x["importance"], reverse=True)


# ------------------------------------------------------------------ Biểu đồ
def export_figures(best_res, fi_list, out_dir, fi_title):
    if not MATPLOTLIB_AVAILABLE:
        return
    os.makedirs(out_dir, exist_ok=True)
    labels, cm = best_res["labels"], np.array(best_res["confusion_matrix"])
    
    # 1. Confusion Matrix
    plt.figure(figsize=(7, 6))
    plt.imshow(cm, cmap=plt.cm.Blues)
    plt.title(f"Confusion Matrix - {best_res['model_name']}", fontweight="bold")
    plt.colorbar()
    plt.xticks(range(len(labels)), labels, rotation=20)
    plt.yticks(range(len(labels)), labels)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, f"{int(cm[i, j])}", ha="center", va="center",
                     color="white" if cm[i, j] > cm.max() / 2 else "black", fontweight="bold")
    plt.ylabel("Nhãn thật")
    plt.xlabel("Nhãn dự đoán")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "confusion_matrix.png"), dpi=300)
    plt.close()

    # 2. Feature Importance
    if fi_list:
        feats = [x["feature"] for x in reversed(fi_list)]
        vals = [x["importance"] * 100 for x in reversed(fi_list)]
        colors = ["#ff7f0e" if f in LC_FEATURES else "#1f77b4" for f in feats]
        plt.figure(figsize=(10, 6))
        bars = plt.barh(feats, vals, color=colors)
        for b in bars:
            plt.text(b.get_width() + 0.2, b.get_y() + b.get_height() / 2, f"{b.get_width():.2f}%",
                     va="center", fontsize=9)
        plt.xlabel("Mức độ đóng góp (%)")
        plt.title(fi_title, fontweight="bold")
        plt.xlim(0, max(vals) * 1.15)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "feature_importance.png"), dpi=300)
        plt.close()

    # 3. Model Comparison
    names = [r["model_name"] for r in best_res.get("_all", [])]
    if names:
        acc = [r["accuracy"] * 100 for r in best_res["_all"]]
        f1 = [r["weighted_f1"] * 100 for r in best_res["_all"]]
        x = np.arange(len(names))
        plt.figure(figsize=(10, 5.5))
        plt.bar(x - 0.18, acc, 0.36, label="Accuracy (%)")
        plt.bar(x + 0.18, f1, 0.36, label="Weighted F1 (%)")
        plt.xticks(x, names, rotation=12)
        plt.ylim(40, 90)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "model_comparison.png"), dpi=300)
        plt.close()


# ------------------------------------------------------------------ Main
def main():
    t_all = time.time()
    spark = create_spark()
    data_path, model_dir, report_dir = resolve_paths()

    df, total_raw, total_clean, dist = load_data(spark, data_path)

    # Lưu bảng đặc trưng đầy đủ (gồm đặc trưng dẫn xuất) để dashboard dùng đúng cột mà mô hình đã học
    df.write.mode("overwrite").parquet(ENRICHED_PATH)
    print(f"   Đã ghi bảng đặc trưng đầy đủ: {ENRICHED_PATH}")

    train_df, test_df = stratified_split(df)
    test_df.select("kepid").write.mode("overwrite").parquet(f"{ENRICHED_PATH}_test_ids")
    train_df, test_df, class_weights = add_class_weights(train_df, test_df)
    n_train, n_test = train_df.count(), test_df.count()
    print(f"\n[PHÂN CHIA PHÂN TẦNG] train={n_train:,} | test={n_test:,}")

    # Huấn luyện các mô hình
    gbt_model, gbt_secs, gbt_params, gbt_cv = train_gbt_ovr(train_df)
    rf_model, rf_secs, rf_params, rf_cv = train_random_forest(train_df)
    dt_model, dt_secs, dt_params, dt_cv, lr_model, lr_secs, lr_params, lr_cv = train_baselines(train_df)

    print("\n" + "=" * 70 + "\nĐÁNH GIÁ TRÊN CÙNG TẬP TEST\n" + "=" * 70)
    results = [
        evaluate_model(gbt_model, test_df, GBT_NAME, gbt_secs, {"best_params": gbt_params, "cv_f1": gbt_cv}),
        evaluate_model(rf_model, test_df, RF_NAME, rf_secs, {"best_params": rf_params, "cv_f1": rf_cv}),
        evaluate_model(dt_model, test_df, DT_NAME, dt_secs, {"best_params": dt_params, "cv_f1": dt_cv}),
        evaluate_model(lr_model, test_df, LR_NAME, lr_secs, {"best_params": lr_params, "cv_f1": lr_cv}),
    ]

    print("\n" + "=" * 78)
    print(f"{'Thuật toán':<34}|{'Accuracy':>10}|{'Weighted F1':>12}|{'Precision':>10}|{'Recall':>8}")
    for r in sorted(results, key=lambda x: x["weighted_f1"], reverse=True):
        print(f"{r['model_name']:<34}|{r['accuracy']*100:>9.2f}%|{r['weighted_f1']:>12.4f}|"
              f"{r['weighted_precision']:>10.4f}|{r['weighted_recall']:>8.4f}")
    print("=" * 78)

    gbt_res = results[0]
    fi_gbt, fi_rf = feature_importance(gbt_model), feature_importance(rf_model)

    # Xuất JSON và biểu đồ
    os.makedirs(report_dir, exist_ok=True)
    payload = {
        "meta": {
            "primary_model": GBT_NAME,
            "n_total_raw": total_raw,
            "n_total_clean": total_clean,
            "n_train": n_train,
            "n_test": n_test,
            "class_distribution": dist,
            "class_weights": class_weights,
            "features": FEATURE_COLS,
            "feature_set": FEATURE_SET,
            "enriched_path": ENRICHED_PATH,
            "seed": SEED,
            "split": f"stratified sampleBy {TRAIN_RATIO:.0%}/{1 - TRAIN_RATIO:.0%}",
            "label_order": gbt_res["labels"],
            "total_pipeline_seconds": round(time.time() - t_all, 1)
        },
        "models": results,
        "feature_importance": {"gbt_ovr": fi_gbt, "random_forest": fi_rf},
    }
    json_path = os.path.join(report_dir, "model_evaluation_metrics.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"\nĐã xuất kết quả JSON: {json_path}")
    export_figures({**gbt_res, "_all": results}, fi_gbt, report_dir,
                   "Mức độ quan trọng của đặc trưng - GBT (OVR, trung bình 3 sub-model)")

    # Lưu cả GBT (mô hình chính) và Random Forest lên HDFS
    gbt_path, rf_path = f"{model_dir}/gbt_ovr", f"{model_dir}/random_forest"
    print(f"\nĐang lưu model: {gbt_path} và {rf_path}")
    try:
        gbt_model.write().overwrite().save(gbt_path)
        rf_model.write().overwrite().save(rf_path)
        print("-> Đã lưu GBT (chính) và Random Forest lên HDFS thành công.")
    except Exception as e:
        print(f"⚠️ Không thể lưu lên HDFS ({e}). Đang lưu thư mục cục bộ...")
        local_model_dir = os.path.join(os.getcwd(), "models")
        os.makedirs(local_model_dir, exist_ok=True)
        gbt_model.write().overwrite().save(os.path.join(local_model_dir, "gbt_ovr"))
        rf_model.write().overwrite().save(os.path.join(local_model_dir, "random_forest"))
        print(f"-> Đã lưu mô hình vào local: {local_model_dir}")

    print(f"\n✅ HOÀN TẤT TOÀN BỘ PIPELINE sau {time.time() - t_all:.1f}s")
    spark.stop()


if __name__ == "__main__":
    main()