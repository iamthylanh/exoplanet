# monitor_resources.py  -  đo CPU / RAM / I/O đĩa trong lúc chạy benchmark
# Cần:  pip install psutil
# Chạy từ D:\BigData\bigdata_exoplanet:
#   python monitor_resources.py 8        (chạy benchmark_bigdata.py 8 và đo tài nguyên)
#   python monitor_resources.py 1
import os
import sys
import time
import json
import subprocess
import psutil
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

cores = sys.argv[1] if len(sys.argv) > 1 else "8"
proc = subprocess.Popen([sys.executable, "benchmark_bigdata.py", cores])
parent = psutil.Process(proc.pid)

t, cpu, ram_sys, ram_proc, rd, wr = [], [], [], [], [], []
io0 = psutil.disk_io_counters()
prev_r, prev_w = io0.read_bytes, io0.write_bytes
start = time.time()
psutil.cpu_percent(None)

while proc.poll() is None:
    time.sleep(1)
    t.append(time.time() - start)
    cpu.append(psutil.cpu_percent(None))                       # CPU toàn hệ thống (%)
    ram_sys.append(psutil.virtual_memory().used / 2**30)       # RAM hệ thống đang dùng (GiB)
    try:
        tree = [parent] + parent.children(recursive=True)
        ram_proc.append(sum(p.memory_info().rss for p in tree if p.is_running()) / 2**30)
    except psutil.Error:
        ram_proc.append(ram_proc[-1] if ram_proc else 0.0)
    io = psutil.disk_io_counters()
    rd.append((io.read_bytes - prev_r) / 2**20)                # MB/s đọc đĩa
    wr.append((io.write_bytes - prev_w) / 2**20)               # MB/s ghi đĩa
    prev_r, prev_w = io.read_bytes, io.write_bytes

avg = lambda v: sum(v) / len(v) if v else 0.0
res = {
    "engine": "resources", "cores": cores, "duration_s": round(time.time() - start, 1),
    "cpu_avg_pct": round(avg(cpu), 1), "cpu_peak_pct": round(max(cpu, default=0), 1),
    "ram_proc_avg_gib": round(avg(ram_proc), 2), "ram_proc_peak_gib": round(max(ram_proc, default=0), 2),
    "ram_sys_peak_gib": round(max(ram_sys, default=0), 2),
    "disk_read_avg_mbps": round(avg(rd), 1), "disk_read_peak_mbps": round(max(rd, default=0), 1),
    "disk_write_avg_mbps": round(avg(wr), 1),
    "total_ram_gib": round(psutil.virtual_memory().total / 2**30, 1),
    "cpu_count": os.cpu_count(), "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
}
with open("bench_results.jsonl", "a", encoding="utf-8") as f:
    f.write(json.dumps(res, ensure_ascii=False) + "\n")
print("\n=== Tài nguyên trong lúc chạy local[%s] ===" % cores)
print(json.dumps(res, ensure_ascii=False, indent=2))

fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
ax[0].plot(t, cpu, color="#1f77b4"); ax[0].set_title("CPU toàn hệ thống (%)", fontweight="bold")
ax[0].set_ylim(0, 105)
ax[1].plot(t, ram_proc, color="#ff7f0e", label="Spark/Python (process)")
ax[1].plot(t, ram_sys, color="gray", ls="--", label="Toàn hệ thống")
ax[1].set_title("RAM (GiB)", fontweight="bold"); ax[1].legend()
ax[2].plot(t, rd, color="#2ca02c", label="Đọc"); ax[2].plot(t, wr, color="#d62728", label="Ghi")
ax[2].set_title("I/O đĩa (MB/s)", fontweight="bold"); ax[2].legend()
for a in ax:
    a.set_xlabel("Thời gian (s)"); a.grid(alpha=0.3)
fig.suptitle(f"Sử dụng tài nguyên khi chạy Spark local[{cores}]")
fig.tight_layout()
os.makedirs("evaluation_reports", exist_ok=True)
out = os.path.join("evaluation_reports", f"resources_local{cores}.png")
fig.savefig(out, dpi=300)
print("Đã lưu", out)