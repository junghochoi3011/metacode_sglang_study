"""Session 5 그림: (a) CUDA graph 효과 OFF/ON, (b) decode step 시간 ON vs OFF.

    python code/make_s05_plots.py      # 제출 폴더 기준 results/ → figures/
입력: results/s05_onebatch.csv (repeat 열 포함), 출력: figures/s05_graph_effect.png
"""
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

BASE = Path(__file__).resolve().parent.parent
TEXT, TEXT2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
COLOR = {512: "#257de0", 2048: "#f47230"}  # 입력 길이별 색 (두 패널 공통)
PRED_OFF_MS = 11.0  # 측정 전 예측한 OFF 시간 (H100 참고 데이터 값)

# (입력, batch, ON/OFF, repeat) → median decode ms
ms = {}
with open(BASE / "results" / "s05_onebatch.csv", newline="") as f:
    for r in csv.DictReader(f):
        arm = "on" if r["run_name"].startswith("base") else "off"
        key = (int(r["input_len"]), int(r["batch_size"]), arm, r["repeat"])
        ms[key] = float(r["median_decode_latency_ms"])

batches = defaultdict(list)
for il, bs, arm, rep in ms:
    if arm == "on" and rep == "r1":
        batches[il].append(bs)
for il in batches:
    batches[il].sort()


def mean(values):
    return sum(values) / len(values)


plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.6), dpi=160)
for ax in (ax1, ax2):
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 16, 64, 128])
    ax.set_xticklabels(["1", "16", "64", "128"])
    ax.set_xlim(0.75, 175)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bdbdbd")
    ax.tick_params(colors=TEXT2, labelsize=8.5)
    ax.set_xlabel("batch size (log scale)", color=TEXT2, fontsize=9)

# (a) 효과 배율: 선은 두 반복의 평균, 점은 반복 각각
ax1.axhline(1.0, color="#9e9e9e", linewidth=0.9)
ax1.text(0.8, 1.06, "1x = no effect", color=TEXT2, fontsize=8)
for il, bss in batches.items():
    eff = {rep: [ms[(il, b, "off", rep)] / ms[(il, b, "on", rep)] for b in bss] for rep in ("r1", "r2")}
    avg = [mean([eff["r1"][i], eff["r2"][i]]) for i in range(len(bss))]
    ax1.plot(bss, avg, color=COLOR[il], linewidth=1.8, solid_capstyle="round", zorder=2)
    for rep in ("r1", "r2"):
        ax1.scatter(bss, eff[rep], s=34, color=COLOR[il], edgecolors=SURFACE, linewidths=1.4, zorder=3)
    if il == 512:
        ax1.annotate(f"{avg[0]:.1f}x", (bss[0], avg[0]), xytext=(7, 2), textcoords="offset points", color=TEXT, fontsize=8.5)
        ax1.annotate(f"{avg[-1]:.2f}x", (bss[-1], avg[-1]), xytext=(-8, 9), textcoords="offset points", color=TEXT, fontsize=8.5)
        ax1.text(4.6, 3.02, "input 512", color=TEXT, fontsize=8.5)
    else:
        ax1.annotate(f"{avg[-1]:.2f}x", (bss[-1], avg[-1]), xytext=(7, -3), textcoords="offset points", color=TEXT, fontsize=8.5)
        ax1.text(1.05, 2.0, "input 2048", color=TEXT, fontsize=8.5)
ax1.set_ylim(0, 3.7)
ax1.set_ylabel("decode step  OFF / ON  (x)", color=TEXT2, fontsize=9)
ax1.set_title("(a) CUDA graph effect on one decode step", color=TEXT, fontsize=10, loc="left")

# (b) step 시간: ON 실선·채운 점, OFF 점선·빈 사각형 (두 반복 평균)
ax2.axhline(PRED_OFF_MS, color="#9e9e9e", linewidth=0.9)
ax2.text(0.8, PRED_OFF_MS - 1.25, "predicted OFF before run: 11 ms (H100 value)", color=TEXT2, fontsize=8)
for il, bss in batches.items():
    for arm, style, marker, face in (("on", "-", "o", COLOR[il]), ("off", (0, (4, 2)), "s", SURFACE)):
        y = [mean([ms[(il, b, arm, "r1")], ms[(il, b, arm, "r2")]]) for b in bss]
        ax2.plot(bss, y, color=COLOR[il], linestyle=style, linewidth=1.8, zorder=2)
        ax2.scatter(bss, y, s=34, marker=marker, facecolors=face, edgecolors=COLOR[il], linewidths=1.4, zorder=3)
ax2.annotate("OFF 15.3-17.4 ms", (64, 17.1), xytext=(-40, 8), textcoords="offset points", color=TEXT, fontsize=8.5)
ax2.annotate("ON 4.9 -> 14.7 ms", (128, 14.74), xytext=(-86, -4), textcoords="offset points", color=TEXT, fontsize=8.5)
ax2.set_ylim(0, 20.5)
ax2.set_ylabel("median decode step (ms)", color=TEXT2, fontsize=9)
ax2.set_title("(b) Decode step time, graph ON vs OFF", color=TEXT, fontsize=10, loc="left")

handles = [
    Line2D([], [], color=COLOR[512], linewidth=1.8, label="input 512"),
    Line2D([], [], color=COLOR[2048], linewidth=1.8, label="input 2048"),
    Line2D([], [], color=TEXT2, linewidth=1.8, marker="o", markersize=5, label="ON (graph on)"),
    Line2D([], [], color=TEXT2, linewidth=1.8, linestyle=(0, (4, 2)), marker="s", markersize=5,
           markerfacecolor=SURFACE, label="OFF (graph off)"),
]
fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, fontsize=8.5,
           bbox_to_anchor=(0.5, 1.0), labelcolor=TEXT)
fig.text(0.01, 0.01, "RTX 4090 · Qwen3-1.7B BF16 · SGLang 0.5.23 one_batch · output 64 · median of 63 decode steps · "
         "2 runs (r1, r2): (a) dots = each run, line = mean; (b) mean of 2 runs",
         color=TEXT2, fontsize=7.2)
fig.tight_layout(rect=(0, 0.04, 1, 0.92))
out = BASE / "figures" / "s05_graph_effect.png"
out.parent.mkdir(exist_ok=True)
fig.savefig(out, facecolor=SURFACE)
print("saved", out)
