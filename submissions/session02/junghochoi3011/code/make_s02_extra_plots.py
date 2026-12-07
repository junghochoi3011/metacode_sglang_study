"""Session 2 과제 추가 그래프 2장.

    python code/make_s02_extra_plots.py

- figures/s02_repeat.png      : 경계점 4곳의 p95 TTFT 3회 (results/*.csv)
- figures/s02_log_a2.png : A2 동시성 32 / 128 구간의 서버 로그 (logs/server_in2k.log)
- figures/s02_log_a1_aligned.png : A1 동시성 32 / 128 구간의 서버 로그 (logs/server_s02_base.log), A2와 같은 형식·같은 가로축
filled marker = SLO 통과, hollow marker = SLO 실패
"""
import csv
import os
import re
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
LOGS = os.path.join(HERE, "..", "logs")
OUT = os.path.join(HERE, "..", "figures")
SLO_TTFT, SLO_ITL = 500.0, 50.0

TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE = "#257de0", "#f47230"
RUN_C, QUEUE_C = "#257de0", "#f47230"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def row(csv_name, conc):
    for r in csv.DictReader(open(os.path.join(RES, csv_name), encoding="utf-8")):
        if int(float(r["max_concurrency"])) == conc:
            return float(r["p95_ttft_ms"]), float(r["p95_itl_ms"])
    raise KeyError((csv_name, conc))


def fig_repeat():
    groups = [  # (label, color, marker, [csv per run], concurrency)
        ("A1  c=32", BLUE, "o", ["s02_base.csv", "s02_base_r2.csv", "s02_base_r3.csv"], 32),
        ("A1  c=64", BLUE, "o", ["s02_base.csv", "s02_base_r2.csv", "s02_base_r3.csv"], 64),
        ("A2  c=8", ORANGE, "s", ["s02_in2k.csv", "s02_in2k_r2.csv", "s02_in2k_r3.csv"], 8),
        ("A2  c=32", ORANGE, "s", ["s02_in2k.csv", "s02_in2k_r2.csv", "s02_in2k_r3.csv"], 32),
    ]
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    style(ax)
    ax.axhline(SLO_TTFT, color=TEXT2, linewidth=1.2, linestyle=(0, (4, 3)), zorder=1)
    ax.annotate("SLO 500 ms", (3.45, SLO_TTFT), xytext=(0, 4), textcoords="offset points",
                fontsize=8.5, color=TEXT2, ha="right")
    for gi, (lab, color, marker, files, c) in enumerate(groups):
        for ri, f in enumerate(files):
            ttft, itl = row(f, c)
            ok = ttft <= SLO_TTFT and itl <= SLO_ITL
            x = gi + (ri - 1) * 0.18
            ax.plot(x, ttft, marker=marker, markersize=8, color=color, linestyle="none",
                    markerfacecolor=color if ok else "white", markeredgewidth=2, zorder=3)
        verdict = "PASS 3/3" if ok else "FAIL 3/3"
        ax.annotate(verdict, (gi, ttft), xytext=(0, 10), textcoords="offset points",
                    ha="center", fontsize=8.5, color=TEXT)
    ax.set_xticks(range(len(groups)), [g[0] for g in groups])
    ax.set_xlim(-0.6, len(groups) - 0.4)
    ax.set_yscale("log")
    ax.set_yticks([200, 500, 1000, 2000], ["200", "500", "1k", "2k"])
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_ylim(250, 2500)
    ax.set_ylabel("p95 TTFT (ms, log scale)", color=TEXT2, fontsize=10)
    ax.set_title("Repeat runs at the boundary  (3 runs each, left→right = run 1, 2, 3)",
                 color=TEXT, fontsize=10.5, loc="left")
    fig.tight_layout()
    path = os.path.join(OUT, "s02_repeat.png")
    fig.savefig(path, dpi=150)
    return path


LINE = re.compile(r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\] (Prefill|Decode) batch.*?"
                  r"token usage: ([\d.]+).*?#running-req: (\d+).*?#queue-req: (\d+)")
LINE_D = re.compile(r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\] Decode batch, #running-req: (\d+).*?"
                    r"token usage: ([\d.]+).*?#queue-req: (\d+)")


def segments(path):
    """Cut the log at each cache flush (= one sweep point). Returns list of [(t, run, queue, usage)]."""
    segs, cur, t0 = [], None, None
    for line in open(path, encoding="utf-8", errors="replace"):
        if "Cache flushed successfully" in line:
            t0 = datetime.strptime(line[1:20], "%Y-%m-%d %H:%M:%S")
            cur = []
            segs.append(cur)
            continue
        if cur is None:
            continue
        m = LINE_D.search(line)
        if m:
            t, run, usage, q = m[1], int(m[2]), float(m[3]), int(m[4])
        else:
            m = LINE.search(line)
            if not m:
                continue
            t, usage, run, q = m[1], float(m[3]), int(m[4]), int(m[5])
        sec = (datetime.strptime(t, "%Y-%m-%d %H:%M:%S") - t0).total_seconds()
        cur.append([sec, run, q, usage])
    # drop the next point's warm-up requests at the tail (they come after a long idle gap)
    for n, seg in enumerate(segs):
        for k in range(1, len(seg)):
            if seg[k][0] - seg[k - 1][0] > 5:
                segs[n] = seg[:k]
                break
    # spread lines that share the same second evenly inside that second
    for seg in segs:
        i = 0
        while i < len(seg):
            j = i
            while j < len(seg) and seg[j][0] == seg[i][0]:
                j += 1
            for k in range(i, j):
                seg[k][0] += (k - i) / (j - i)
            i = j
    return segs


def fig_server_log(log_name, picks, suptitle, out_name, xlims=None):
    """Same layout for A1 and A2 so the two figures can be compared 1:1."""
    segs = segments(os.path.join(LOGS, log_name))  # c = 1, 8, 32, 64, 128
    fig, axes = plt.subplots(2, 2, figsize=(10, 5.6), sharex="col",
                             gridspec_kw={"height_ratios": [1.6, 1]})
    for col, (si, title) in enumerate(picks):
        seg = segs[si]
        t = [p[0] for p in seg]
        top, bot = axes[0][col], axes[1][col]
        style(top)
        style(bot)
        top.plot(t, [p[1] for p in seg], color=RUN_C, linewidth=2, label="#running-req")
        top.plot(t, [p[2] for p in seg], color=QUEUE_C, linewidth=2, label="#queue-req")
        top.set_ylim(0, 150)
        top.set_title(title, color=TEXT, fontsize=10.5, loc="left")
        bot.plot(t, [p[3] for p in seg], color=TEXT2, linewidth=2)
        bot.axhline(1.0, color=TEXT2, linewidth=1, linestyle=(0, (4, 3)))
        bot.set_ylim(0, 1.08)
        bot.set_xlabel("seconds since this point started", color=TEXT2, fontsize=9.5)
        if xlims:
            bot.set_xlim(*xlims[col])
        if col == 0:
            top.set_ylabel("requests", color=TEXT2, fontsize=10)
            bot.set_ylabel("token usage", color=TEXT2, fontsize=10)
            top.legend(frameon=False, fontsize=8.5, loc="center right", bbox_to_anchor=(1.0, 0.68))
        mr, mq, mu = max(p[1] for p in seg), max(p[2] for p in seg), max(p[3] for p in seg)
        top.annotate(f"max running {mr}  ·  max queue {mq}  ·  max usage {mu:.2f}", (0.02, 0.93),
                     xycoords="axes fraction", fontsize=8.5, color=TEXT)
    fig.suptitle(suptitle, color=TEXT, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    path = os.path.join(OUT, out_name)
    fig.savefig(path, dpi=150)
    return path, [axes[1][c].get_xlim() for c in range(2)]


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    print("saved", fig_repeat())
    a2_path, a2_xlims = fig_server_log(
        "server_in2k.log",
        [(2, "A2 c=32  (queue builds, memory still free)"), (4, "A2 c=128  (memory full, running stuck at 50)")],
        "A2 (input 2048) server log: server_in2k.log", "s02_log_a2.png")
    print("saved", a2_path)
    # A1 uses the same time axis as A2 so the two figures line up
    a1_path, _ = fig_server_log(
        "server_s02_base.log",
        [(2, "A1 c=32  (short queue, low memory)"), (4, "A1 c=128  (all 128 run, memory not full)")],
        "A1 (input 512) server log: server_s02_base.log", "s02_log_a1_aligned.png", xlims=a2_xlims)
    print("saved", a1_path)
