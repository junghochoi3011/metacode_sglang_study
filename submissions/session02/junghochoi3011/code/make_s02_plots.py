"""Session 2 과제 Part B 그래프 2장.

    python code/make_s02_plots.py   (results/ 의 CSV를 읽어 figures/ 에 PNG 저장)

filled marker = SLO 통과, hollow marker = SLO 실패 (p95 TTFT <= 500 ms, p95 ITL <= 50 ms)
"""
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
OUT = os.path.join(HERE, "..", "figures")
SLO_TTFT, SLO_ITL = 500.0, 50.0

TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = [  # (csv, label, color, marker)
    ("s02_base.csv", "A1  input 512", "#257de0", "o"),
    ("s02_in2k.csv", "A2  input 2048", "#f47230", "s"),
]


def load(name):
    rows = []
    for r in csv.DictReader(open(os.path.join(RES, name), encoding="utf-8")):
        c = int(float(r["max_concurrency"]))
        tt, it = float(r["p95_ttft_ms"]), float(r["p95_itl_ms"])
        rows.append(dict(c=c, thr=float(r["output_throughput"]), ttft=tt, itl=it,
                         ok=tt <= SLO_TTFT and it <= SLO_ITL))
    return sorted(rows, key=lambda r: r["c"])


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def points(ax, xs, ys, oks, color, marker):
    for x, y, ok in zip(xs, ys, oks):
        ax.plot(x, y, marker=marker, markersize=8, color=color,
                markerfacecolor=color if ok else "white", markeredgewidth=2,
                markeredgecolor=color, linestyle="none", zorder=3)


def legend_handles():
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], color=c, marker=m, markersize=8, linewidth=2, label=lab)
          for _, lab, c, m in SERIES]
    hs += [Line2D([], [], color=TEXT2, marker="o", markersize=7, linestyle="none", label="SLO pass"),
           Line2D([], [], color=TEXT2, marker="o", markersize=7, markerfacecolor="white",
                  markeredgewidth=2, linestyle="none", label="SLO fail")]
    return hs


def fig_concurrency(data):
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    style(ax)
    for (name, lab, color, marker), rows in zip(SERIES, data):
        xs = [r["c"] for r in rows]
        ys = [r["thr"] for r in rows]
        ax.plot(xs, ys, color=color, linewidth=2, zorder=2)
        points(ax, xs, ys, [r["ok"] for r in rows], color, marker)
        ax.annotate(lab.split()[0], (xs[-1], ys[-1]), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=9, color=TEXT)
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 8, 32, 64, 128], ["1", "8", "32", "64", "128"])
    ax.set_xlim(0.8, 190)
    ax.set_ylim(0, None)
    ax.set_xlabel("max concurrency (closed-loop)", color=TEXT2, fontsize=10)
    ax.set_ylabel("output throughput (tok/s)", color=TEXT2, fontsize=10)
    ax.set_title("Concurrency vs output throughput  (RTX 4090, Qwen3-1.7B, output 256)",
                 color=TEXT, fontsize=10.5, loc="left")
    ax.legend(handles=legend_handles(), frameon=False, fontsize=8.5, loc="upper left")
    fig.tight_layout()
    path = os.path.join(OUT, "s02_concurrency.png")
    fig.savefig(path, dpi=150)
    return path


def fig_curve(data):
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    style(ax)
    ax.axhline(SLO_TTFT, color=TEXT2, linewidth=1.2, linestyle=(0, (4, 3)), zorder=1)
    ax.annotate("SLO p95 TTFT 500 ms", (4300, SLO_TTFT), xytext=(0, 4), textcoords="offset points",
                fontsize=8.5, color=TEXT2)
    for (name, lab, color, marker), rows in zip(SERIES, data):
        xs = [r["thr"] for r in rows]
        ys = [r["ttft"] for r in rows]
        ax.plot(xs, ys, color=color, linewidth=2, zorder=2)
        points(ax, xs, ys, [r["ok"] for r in rows], color, marker)
        for r in rows:
            # A1 c=64 sits where the line folds back; put its label above-left
            off = (-38, 6) if (name == "s02_base.csv" and r["c"] == 64) else (6, -11)
            ax.annotate(f"c={r['c']}", (r["thr"], r["ttft"]), xytext=off,
                        textcoords="offset points", fontsize=8, color=TEXT2)
    ax.set_yscale("log")
    ax.set_yticks([50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000],
                  ["50", "100", "200", "500", "1k", "2k", "5k", "10k", "20k"])
    ax.set_xlim(0, 5800)
    ax.set_xlabel("output throughput (tok/s)", color=TEXT2, fontsize=10)
    ax.set_ylabel("p95 TTFT (ms, log scale)", color=TEXT2, fontsize=10)
    ax.set_title("Throughput vs p95 TTFT  (label = max concurrency)", color=TEXT, fontsize=10.5, loc="left")
    ax.legend(handles=legend_handles(), frameon=False, fontsize=8.5, loc="upper left")
    fig.tight_layout()
    path = os.path.join(OUT, "s02_curve.png")
    fig.savefig(path, dpi=150)
    return path


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    data = [load(s[0]) for s in SERIES]
    print("saved", fig_concurrency(data))
    print("saved", fig_curve(data))
