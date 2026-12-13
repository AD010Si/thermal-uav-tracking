"""Accuracy vs CPU latency of the exported YOLO variants (README figure).

    python scripts/plot_edge_tradeoff.py   # reads docs/results/edge_benchmark.csv
"""
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
FP32, INT8 = "#257de0", "#f47230"  # categorical slots 1, 2 (validated pair)
LABELS = {
    "yolo11n_512x640.onnx": "n 512×640",
    "yolo11n_512x640_int8_minmax_pc_fp32head.onnx": "n 512×640",
    "yolo11n_544x672.onnx": "n 544×672",
    "yolo11n_544x672_int8_minmax_pc_fp32head.onnx": "n 544×672",
    "yolo11n_640x640.onnx": "n 640×640",
    "yolo11s_512x640.onnx": "s 512×640",
}


def main(src="docs/results/edge_benchmark.csv", out="docs/figures/m4_accuracy_vs_latency.png"):
    rows = [r for r in csv.DictReader(open(src)) if r["threads"] == "1" and r["model"] in LABELS]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=150)
    for r in rows:
        int8 = "int8" in r["model"]
        x, y = float(r["total_ms"]), float(r["mAP50-95"])
        ax.scatter(x, y, s=70, marker="s" if int8 else "o", color=INT8 if int8 else FP32,
                   edgecolor="white", linewidth=1.5, zorder=3)
        ax.annotate(LABELS[r["model"]], (x, y), xytext=(7, -3), textcoords="offset points", color=INK, fontsize=9)
    ax.scatter([], [], s=70, marker="o", color=FP32, label="FP32")
    ax.scatter([], [], s=70, marker="s", color=INT8, label="INT8 (detection head FP32)")
    ax.legend(frameon=False, loc="lower right", labelcolor=INK)
    ax.set_xscale("log")
    ax.set_xticks([100, 150, 200, 300, 400])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlim(95, 480)
    ax.set_xlabel("Latency per image, 1 CPU thread (ms, log scale)  ←  faster", color=INK2)
    ax.set_ylabel("Test mAP@50-95", color=INK2)
    ax.grid(True, color=GRID, linewidth=0.8, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, length=0)
    ax.set_title("YOLO11 on a laptop CPU (Intel i3-6006U): accuracy vs latency", loc="left", color=INK, fontsize=11)
    fig.text(0.01, 0.01, "Quantising the whole model to INT8 scores mAP 0 (not shown). Up and left is better.",
             color=INK2, fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out, facecolor="white")
    print("wrote", out)


if __name__ == "__main__":
    main()
