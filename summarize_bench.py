# summarize_bench.py  -  tổng hợp bench_results.jsonl thành bảng + biểu đồ
# Chạy sau khi đã chạy benchmark_bigdata.py nhiều lần:  python summarize_bench.py
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rows = []
with open("bench_results.jsonl", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if line:
            rows.append(json.loads(line))

# Lấy lần chạy mới nhất cho mỗi cấu hình
spark_by_cores, pandas_row = {}, None
for r in rows:
    if r["engine"] == "spark":
        spark_by_cores[str(r["cores"])] = r
    elif r["engine"] == "pandas":
        pandas_row = r

numeric = sorted((int(k), v) for k, v in spark_by_cores.items() if k.isdigit())
if not numeric:
    raise SystemExit("Chưa có kết quả Spark với số core cụ thể (1, 2, 4, 8).")

base_cores, base = numeric[0]
t_base = base["t_pipeline_s"]

print("\n=== Khả năng mở rộng (Spark local[n]) ===")
print(f"{'Số core':>8} | {'Thời gian (s)':>13} | {'Throughput (dòng/s)':>20} | {'Speedup':>8} | {'Hiệu suất':>9}")
table = []
for n, r in numeric:
    t = r["t_pipeline_s"]
    speedup = t_base / t * 1.0
    # hiệu suất so với cấu hình nhỏ nhất đã đo
    eff = speedup / (n / base_cores)
    table.append((n, t, r["throughput_rows_per_s"], speedup, eff))
    print(f"{n:>8} | {t:>13.1f} | {r['throughput_rows_per_s']:>20,} | {speedup:>8.2f} | {eff*100:>8.1f}%")

if "*" in spark_by_cores:
    r = spark_by_cores["*"]
    print(f"\nlocal[*] (cpu_count={r.get('cpu_count')}): {r['t_pipeline_s']} s, "
          f"{r['throughput_rows_per_s']:,} dòng/s")

n_raw = next(iter(spark_by_cores.values()))["n_raw"]
print(f"\nTổng số dòng thô: {n_raw:,}")

if pandas_row:
    est = pandas_row["est_seconds_all_4210_files"]
    best_t = min(r["t_pipeline_s"] for _, r in numeric)
    print("\n=== Spark so với pandas (máy đơn, đọc tuần tự) ===")
    print(f"pandas: {pandas_row['files']} file trong {pandas_row['seconds']} s "
          f"-> ước lượng 4.210 file: {est:,.0f} s")
    print(f"Spark tốt nhất: {best_t:.1f} s  ->  Spark nhanh hơn khoảng {est / best_t:.1f} lần")

# Biểu đồ
cores = [t[0] for t in table]
times = [t[1] for t in table]
speed = [t[3] for t in table]
ideal = [c / base_cores for c in cores]

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].plot(cores, times, "o-", color="#1f77b4")
for c, t in zip(cores, times):
    ax[0].annotate(f"{t:.0f}s", (c, t), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=9)
ax[0].set_xlabel("Số core (local[n])")
ax[0].set_ylabel("Thời gian pipeline (giây)")
ax[0].set_title("Thời gian xử lý theo số core", fontweight="bold")
ax[0].set_xticks(cores)
ax[0].grid(alpha=0.3)

ax[1].plot(cores, speed, "o-", color="#ff7f0e", label="Thực tế")
ax[1].plot(cores, ideal, "--", color="gray", label="Lý tưởng")
for c, s in zip(cores, speed):
    ax[1].annotate(f"{s:.2f}x", (c, s), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=9)
ax[1].set_xlabel("Số core (local[n])")
ax[1].set_ylabel("Speedup")
ax[1].set_title("Speedup so với cấu hình nhỏ nhất", fontweight="bold")
ax[1].set_xticks(cores)
ax[1].grid(alpha=0.3)
ax[1].legend()

fig.tight_layout()
os.makedirs("evaluation_reports", exist_ok=True)
fig.savefig(os.path.join("evaluation_reports", "bench_scaling.png"), dpi=300)
print("\nĐã lưu evaluation_reports\\bench_scaling.png")