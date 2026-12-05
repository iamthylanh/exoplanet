# dashboard.py  -  chạy:  python -m streamlit run dashboard.py
import os
import json
import time
import streamlit as st
import pandas as pd
import plotly.express as px
from pyspark.sql import SparkSession
from pyspark.ml import PipelineModel
from pyspark.ml.classification import OneVsRestModel
from pyspark.ml.functions import vector_to_array

st.set_page_config(page_title="Exoplanet Candidate Dashboard", page_icon="🔭", layout="wide")

HDFS = "hdfs://localhost:9000/exoplanet"
# Nạp dữ liệu đặc trưng đã làm giàu
FEATURES_PATH = f"{HDFS}/processed/features_enriched"
FEATURES_BACKUP_PATH = f"{HDFS}/processed/features"

REPORT_DIR = os.environ.get("EXOPLANET_REPORT_DIR", os.path.join(os.getcwd(), "evaluation_reports"))
METRICS_PATH = os.path.join(REPORT_DIR, "model_evaluation_metrics.json")

# Danh sách đầy đủ 23 đặc trưng đồng bộ với train_model.py v4
FEATURE_COLS = [
    "koi_period", "koi_duration", "koi_depth", "koi_prad",
    "koi_teq", "koi_insol", "koi_steff", "koi_slogg", "koi_srad",
    "flux_mean", "flux_std", "flux_range", "flux_err_mean", "snr", "num_points",
    "radius_ratio", "log_depth_ratio", "log_star_density", "log_dur_ratio",
    "rel_flux_std", "rel_flux_range", "rel_flux_err", "depth_to_scatter"
]
LABEL_COLORS = {"CONFIRMED": "#2ecc71", "CANDIDATE": "#f39c12", "FALSE POSITIVE": "#e74c3c"}


@st.cache_resource
def get_spark():
    return (SparkSession.builder.appName("Dashboard").master("local[*]")
            .config("spark.driver.memory", "4g").getOrCreate())


@st.cache_data
def load_data():
    spark = get_spark()
    try:
        return spark.read.parquet(FEATURES_PATH).toPandas()
    except Exception:
        return spark.read.parquet(FEATURES_BACKUP_PATH).toPandas()


@st.cache_resource
def load_model():
    # Ưu tiên nạp từ local folder do train_model đã lưu về local models/gbt_ovr
    local_path = os.path.join(os.getcwd(), "models", "gbt_ovr")
    hdfs_path = f"{HDFS}/models/gbt_ovr"
    
    if os.path.exists(local_path):
        return PipelineModel.load(local_path)
    return PipelineModel.load(hdfs_path)


@st.cache_data
def load_light_curve(kepid):
    path = f"{HDFS}/raw/lightcurves/KIC_{kepid}.csv"
    lc = get_spark().read.csv(path, header=True, inferSchema=True).select("time", "pdcsap_flux").na.drop()
    return lc.toPandas()


@st.cache_data
def load_metrics(mtime):
    with open(METRICS_PATH, encoding="utf-8") as f:
        return json.load(f)


def predict_proba(model, row_dict):
    """Tính xác suất từng lớp cho 1 mẫu đối tượng."""
    spark = get_spark()
    labels = model.stages[0].labels
    feats = spark.createDataFrame([row_dict])
    for stage in model.stages[:-1]:
        feats = stage.transform(feats)
    if feats.count() == 0:
        return labels, None
    last = model.stages[-1]
    if isinstance(last, OneVsRestModel):
        scores = [float(m.transform(feats).select("probability").first()["probability"][1])
                  for m in last.models]
        total = sum(scores) or 1.0
        return labels, [s / total for s in scores]
    return labels, list(last.transform(feats).select("probability").first()["probability"])


@st.cache_resource(show_spinner="Đang tính trước dự đoán cho toàn bộ ngôi sao (1 lần)...")
def precompute_predictions():
    """Suy luận THEO LÔ: chạy mô hình 1 lần trên toàn bộ bảng đặc trưng, trả về
    {kepid: (labels, probs)}. Mỗi lần bấm nút chỉ còn là tra từ điển (O(1))."""
    spark = get_spark()
    model = load_model()
    data = load_data()
    labels = model.stages[0].labels
    cols = ["kepid", "koi_disposition"] + [c for c in FEATURE_COLS if c in data.columns]
    pdf = data[cols].copy()
    for c in cols[2:]:
        pdf[c] = pdf[c].astype(float)
    feats = spark.createDataFrame(pdf)
    for stage in model.stages[:-1]:
        feats = stage.transform(feats)
    feats = feats.cache()
    last = model.stages[-1]
    if isinstance(last, OneVsRestModel):
        merged = None
        for i, m in enumerate(last.models):
            part = (m.transform(feats)
                    .select("kepid", vector_to_array("probability")[1].alias(f"s{i}"))
                    .toPandas())
            merged = part if merged is None else merged.merge(part, on="kepid")
        score_cols = [f"s{i}" for i in range(len(last.models))]
        out = {}
        for _, r in merged.iterrows():
            sc = [float(r[c]) for c in score_cols]
            total = sum(sc) or 1.0
            out[int(r["kepid"])] = (labels, [s / total for s in sc])
        return out
    res = (last.transform(feats)
           .select("kepid", vector_to_array("probability").alias("p")).toPandas())
    return {int(r["kepid"]): (labels, [float(x) for x in r["p"]]) for _, r in res.iterrows()}


df = load_data()
metrics =load_metrics(os.path.getmtime(METRICS_PATH)) if os.path.exists(METRICS_PATH) else None

# ============ HEADER ============
st.title("🔭 Dashboard Phát hiện Ứng viên Ngoại hành tinh")
st.caption("Dữ liệu Kepler — xử lý bằng Apache Spark, phân loại bằng Spark MLlib (Gradient-Boosted Trees v4, 23 đặc trưng)")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Tổng số mục tiêu", f"{len(df):,}")
c2.metric("✅ CONFIRMED", int((df["koi_disposition"] == "CONFIRMED").sum()))
c3.metric("🟡 CANDIDATE", int((df["koi_disposition"] == "CANDIDATE").sum()))
c4.metric("❌ FALSE POSITIVE", int((df["koi_disposition"] == "FALSE POSITIVE").sum()))
st.divider()

tab1, tab2, tab3, tab4 = st.tabs(["📊 Tổng quan", "🧠 Mô hình", "🌟 Tra cứu", "🎯 Dự đoán trực tiếp"])

# --- TAB 1 ---
with tab1:
    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Phân bố ứng viên theo lớp")
        lc_counts = df["koi_disposition"].value_counts().reset_index()
        lc_counts.columns = ["Nhãn", "Số lượng"]
        fig1 = px.pie(lc_counts, names="Nhãn", values="Số lượng", hole=0.45,
                      color="Nhãn", color_discrete_map=LABEL_COLORS)
        fig1.update_traces(textinfo="label+percent")
        st.plotly_chart(fig1, use_container_width=True)
    with col_b:
        st.subheader("Chu kỳ quỹ đạo theo nhãn (log scale)")
        fig2 = px.box(df, x="koi_disposition", y="koi_period", color="koi_disposition",
                      points="all", log_y=True, color_discrete_map=LABEL_COLORS)
        fig2.update_layout(showlegend=False)
        st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Quan hệ Bán kính hành tinh — Nhiệt độ cân bằng")
    fig3 = px.scatter(df, x="koi_teq", y="koi_prad", color="koi_disposition", size="koi_depth",
                      hover_data=["kepid", "koi_period"], color_discrete_map=LABEL_COLORS, log_y=True,
                      labels={"koi_teq": "Nhiệt độ cân bằng (K)", "koi_prad": "Bán kính hành tinh (R⊕)"})
    st.plotly_chart(fig3, use_container_width=True)

# --- TAB 2 ---
with tab2:
    if metrics is None:
        st.warning(f"Chưa có file số liệu: {METRICS_PATH}.")
    else:
        meta, models = metrics["meta"], metrics["models"]
        main = next(m for m in models if m["model_name"] == meta["primary_model"])
        lr = next((m for m in models if m["model_name"].startswith("Multinomial")), None)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric(f"Accuracy ({main['model_name']})", f"{main['accuracy'] * 100:.2f}%")
        m2.metric("Weighted F1", f"{main['weighted_f1'] * 100:.2f}%")
        if lr:
            diff = (main["accuracy"] - lr["accuracy"]) * 100
            m3.metric("So với Logistic Regression", f"{diff:+.1f} điểm %",
                      delta=f"{lr['accuracy'] * 100:.1f}% → {main['accuracy'] * 100:.1f}%")
        m4.metric("Số mẫu train / test", f"{meta['n_train']} / {meta['n_test']}")
        st.caption(f"Đánh giá trên tập test độc lập (20%). Phân chia phân tầng: {meta['split']}.")

        st.subheader("So sánh các mô hình (cùng tập test)")
        cmp_df = pd.DataFrame([{
            "Mô hình": m["model_name"], "Accuracy (%)": round(m["accuracy"] * 100, 2),
            "Weighted F1": round(m["weighted_f1"], 4), "Precision": round(m["weighted_precision"], 4),
            "Recall": round(m["weighted_recall"], 4), "Thời gian train (s)": round(m["train_seconds"], 1),
        } for m in models])
        st.dataframe(cmp_df, use_container_width=True, hide_index=True)

        if "feature_importance" in metrics and "gbt_ovr" in metrics["feature_importance"]:
            st.subheader("Mức độ quan trọng của đặc trưng (GBT OVR)")
            fi = pd.DataFrame(metrics["feature_importance"]["gbt_ovr"])
            fig4 = px.bar(fi, x="importance", y="feature", orientation="h",
                          color="importance", color_continuous_scale="Blues",
                          labels={"importance": "Mức độ quan trọng", "feature": "Đặc trưng"})
            fig4.update_yaxes(categoryorder="total ascending")
            st.plotly_chart(fig4, use_container_width=True)

        st.subheader("Ma trận nhầm lẫn (GBT OVR)")
        labs = main["labels"]
        cm = pd.DataFrame(main["confusion_matrix"], index=[f"Thật: {l}" for l in labs],
                          columns=[f"Đoán: {l}" for l in labs]).astype(int)
        st.plotly_chart(px.imshow(cm, text_auto=True, color_continuous_scale="Blues"), use_container_width=True)

        st.subheader("Recall theo từng lớp")
        rec = pd.DataFrame({"Nhãn": labs, "Recall (%)": [round(main["per_class"][l]["recall"] * 100, 1) for l in labs]})
        fig6 = px.bar(rec, x="Nhãn", y="Recall (%)", color="Nhãn", color_discrete_map=LABEL_COLORS, text="Recall (%)")
        fig6.update_traces(texttemplate="%{text}%", textposition="outside")
        fig6.update_yaxes(range=[0, 100])
        st.plotly_chart(fig6, use_container_width=True)

# --- TAB 3 ---
with tab3:
    st.subheader("Tra cứu chi tiết một ứng viên")
    sel = st.selectbox("Chọn Kepler ID", df["kepid"].sort_values().unique(), key="lookup")
    row = df[df["kepid"] == sel].iloc[0]
    color = LABEL_COLORS.get(row["koi_disposition"], "#999")
    st.markdown(f"<h3>Nhãn: <span style='color:{color}'>{row['koi_disposition']}</span></h3>", unsafe_allow_html=True)
    a, b, c, d = st.columns(4)
    a.metric("Chu kỳ quỹ đạo", f"{row['koi_period']:.2f} ngày")
    b.metric("Độ sâu transit", f"{row['koi_depth']:.1f} ppm")
    c.metric("Bán kính hành tinh", f"{row['koi_prad']:.2f} R⊕")
    d.metric("Nhiệt độ cân bằng", f"{row['koi_teq']:.0f} K")
    with st.spinner("Đang tải light curve..."):
        try:
            lc_pd = load_light_curve(sel)
            if len(lc_pd) > 0:
                fig_lc = px.line(lc_pd, x="time", y="pdcsap_flux", title=f"Light curve — KIC {sel}",
                                 labels={"time": "Thời gian (BKJD)", "pdcsap_flux": "Độ sáng (flux)"})
                fig_lc.update_traces(line=dict(width=1, color="#3498db"))
                st.plotly_chart(fig_lc, use_container_width=True)
        except Exception:
            st.info("Không tìm thấy file light curve chi tiết của mục tiêu này trên HDFS.")
    st.subheader("Bảng dữ liệu chi tiết")
    st.dataframe(df[df["kepid"] == sel], use_container_width=True)

# --- TAB 4 ---
with tab4:
    st.subheader("🎯 Chọn một ngôi sao — để mô hình tự phân loại")
    selected = st.selectbox("Chọn Kepler ID để phân tích", df["kepid"].sort_values().unique(), key="predict")
    row = df[df["kepid"] == selected].iloc[0]
    with st.spinner("Đang tải light curve..."):
        try:
            lc_pd = load_light_curve(selected)
            if len(lc_pd) > 0:
                fig_lc2 = px.line(lc_pd, x="time", y="pdcsap_flux", title=f"Tín hiệu ánh sáng thô — KIC {selected}")
                fig_lc2.update_traces(line=dict(width=1, color="#9b59b6"))
                st.plotly_chart(fig_lc2, use_container_width=True)
        except Exception:
            pass

    if st.button("🔍 Phân tích ngôi sao này", type="primary"):
        try:
            with st.spinner("Mô hình đang phân tích..."):
                t_start = time.perf_counter()
                cache = precompute_predictions()
                if int(selected) in cache:
                    labels, probs = cache[int(selected)]      # tra cứu tức thì
                else:
                    labels, probs = load_model().stages[0].labels, None
                latency_ms = (time.perf_counter() - t_start) * 1000
        except Exception as e:
            st.error(f"Lỗi khi nạp hoặc suy luận mô hình: {e}")
            st.stop()
            
        if probs is None:
            st.error("Ngôi sao này thiếu dữ liệu đặc trưng cần thiết.")
            st.stop()

        best = max(range(len(probs)), key=lambda i: probs[i])
        predicted = labels[best]
        st.markdown(f"<h2>Kết quả dự đoán: <span style='color:{LABEL_COLORS.get(predicted, '#999')}'>"
                    f"{predicted}</span></h2>", unsafe_allow_html=True)
        r1, r2, r3 = st.columns(3)
        r1.metric("Độ tin cậy", f"{probs[best] * 100:.1f}%")
        r2.metric("Nhãn thật (NASA)", row["koi_disposition"],
                  delta="Khớp ✅" if predicted == row["koi_disposition"] else "Lệch ⚠️")
        r3.metric("Độ trễ suy luận", f"{latency_ms:.1f} ms")
        
        st.subheader("Xác suất dự đoán cho từng lớp")
        prob_df = pd.DataFrame({"Nhãn": labels, "Xác suất (%)": [p * 100 for p in probs]})
        fig_prob = px.bar(prob_df, x="Nhãn", y="Xác suất (%)", color="Nhãn",
                          color_discrete_map=LABEL_COLORS, text="Xác suất (%)")
        fig_prob.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig_prob.update_yaxes(range=[0, 100])
        st.plotly_chart(fig_prob, use_container_width=True)

st.divider()
st.caption("Đồ án Nhập môn Big Data — Phát hiện ứng viên ngoại hành tinh từ Kepler bằng Apache Spark")