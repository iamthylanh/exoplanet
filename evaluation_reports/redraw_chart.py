import os
import json
import numpy as np
import matplotlib.pyplot as plt

report_file = os.path.join("evaluation_reports", "model_evaluation_metrics.json")
with open(report_file, "r", encoding="utf-8") as f:
    data = json.load(f)

models = data["models"]
names = [m["model_name"] for m in models]
acc = [m["accuracy"] * 100 for m in models]
f1 = [m["weighted_f1"] * 100 for m in models]

x = np.arange(len(names))
width = 0.36

plt.figure(figsize=(11, 6))
rects1 = plt.bar(x - width/2, acc, width, label="Accuracy (%)", color="#1f77b4")
rects2 = plt.bar(x + width/2, f1, width, label="Weighted F1 (%)", color="#ff7f0e")

for rect in rects1:
    h = rect.get_height()
    plt.text(rect.get_x() + rect.get_width() / 2., h + 0.8,
             f"{h:.1f}%", ha='center', va='bottom', fontsize=9, fontweight='bold')

for rect in rects2:
    h = rect.get_height()
    plt.text(rect.get_x() + rect.get_width() / 2., h + 0.8,
             f"{h:.1f}%", ha='center', va='bottom', fontsize=9, fontweight='bold')

plt.title("So sánh hiệu năng 4 thuật toán Machine Learning trên Apache Spark",
          fontsize=12, fontweight='bold', pad=15)
plt.ylabel("Hiệu năng (%)", fontsize=11, fontweight='bold')
plt.xticks(x, names, rotation=10, fontsize=10)
plt.ylim(40, 85)
plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.legend(loc='upper right', framealpha=0.9)
plt.tight_layout()

output_path = os.path.join("evaluation_reports", "model_comparison.png")
plt.savefig(output_path, dpi=300)
plt.close()
print(f"Đã cập nhật biểu đồ có phần trăm thành công: {output_path}")