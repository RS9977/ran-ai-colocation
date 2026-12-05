"""Summary figure of stages 1, 1b and 2 from the committed result files (CPU only).

    python bench/make_figure.py   ->  results/summary.png
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
S1 = os.path.join(RES, "NVIDIA_L40S-20261204-230300", "stage1.json")
S1B = os.path.join(RES, "NVIDIA_L40S-20261204-235801", "stage1b.json")
S2 = os.path.join(RES, "NVIDIA_L40S-20261204-235801", "stage2.json")
OVR = os.path.join(RES, "NVIDIA_L40S-20261205-000214", "overhead_repeat.json")

# colors: one per entity, validated as a set (CVD and normal-vision separation pass);
# orange and aqua are below 3:1 on white, so every bar carries a visible value label
FREE, CHUNK, YIELD, REF = "#f47230", "#257de0", "#00b894", "#9a9a9a"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 9.5, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK, "axes.titleweight": "bold",
    "axes.titlesize": 10.5, "axes.titlelocation": "left", "axes.titlecolor": INK,
})


def load(p):
    with open(p) as f:
        return json.load(f)


def style(ax, log=False):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color=GRID, linewidth=0.8, which="both" if log else "major")
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)


def hbars(ax, labels, values, colors, fmt, log=False, maxes=None, xlim=None):
    y = list(range(len(labels)))[::-1]
    ax.barh(y, values, color=colors, height=0.62, edgecolor="white", linewidth=2)
    if maxes is not None:
        ax.scatter(maxes, y, marker="|", s=160, color=INK, linewidths=1.6, zorder=3)
    ax.set_yticks(y, labels)
    if log:
        ax.set_xscale("log")
    if xlim:
        ax.set_xlim(*xlim)
    for yi, v, m in zip(y, values, maxes if maxes is not None else [None] * len(values)):
        x = max(v, m) if m is not None else v
        txt = fmt(v) if m is None else f"{fmt(v)}  (max {fmt(m)})"
        ax.text(x * (1.12 if log else 1.0) + (0 if log else 0.015 * ax.get_xlim()[1]), yi,
                txt, va="center", ha="left", color=INK, fontsize=8.5,
                bbox=dict(facecolor="white", edgecolor="none", pad=1.0))
    style(ax, log)


def main():
    s1, s1b, s2, ovr = load(S1), load(S1B), load(S2), load(OVR)
    fig, axes = plt.subplots(2, 3, figsize=(17, 10))
    fig.subplots_adjust(left=0.115, right=0.975, top=0.80, bottom=0.085, wspace=0.75,
                        hspace=0.62)
    fig.suptitle("Making AI kernels yield to a periodic slot on a shared GPU (NVIDIA L40S)",
                 x=0.015, ha="left", fontsize=14, fontweight="bold", color=INK)
    fig.text(0.015, 0.915,
             "Stage 1: hand-written yieldable matmul.  Stage 1b: co-location with a periodic "
             "slot kernel (20,000 slots per condition).\nStage 2: the same property generated "
             "automatically by a source-to-source pass.  Bars: p99 (p99.9 in b, c); black tick: "
             "worst case observed.  One run per stage; times are host-observed.",
             ha="left", va="top", color=INK2, fontsize=9.5)

    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=FREE, label="AI not managed / kernel cannot stop"),
                        Patch(color=CHUNK, label="chunk gate (offline duration bounds)"),
                        Patch(color=YIELD, label="yieldable kernel / yield gate"),
                        Patch(color=REF, label="reference (hand-written kernel)")],
               loc="upper left", bbox_to_anchor=(0.012, 0.875), ncol=4, frameon=False,
               fontsize=9.5, handlelength=1.2)

    # (a) stage 1: how long until a running kernel stops
    ax = axes[0, 0]
    yl = s1["yield_latency"][0]           # 8192 x 8192 x 4096
    rows = [("No yield\n(runs to the end)", yl["L0"]["remaining_runtime_us"], FREE),
            ("Yield between tiles (L1)", yl["L1"]["latency_us"], YIELD),
            ("Yield every 16 k-steps", yl["L2/k16"]["latency_us"], YIELD),
            ("Yield every 4 k-steps", yl["L2/k4"]["latency_us"], YIELD)]
    ax.axvspan(800, 1400, color="#f1f1f1", zorder=0)
    hbars(ax, [r[0] for r in rows], [r[1]["p99"] for r in rows], [r[2] for r in rows],
          lambda v: f"{v:,.0f}", log=True, maxes=[r[1]["max"] for r in rows], xlim=(10, 3e5))
    ax.set_xlabel("stop request -> kernel exit, p99 (µs, log)\n"
                  "gray band: SlotGuard's chunk limits on the laptop (0.8-1.4 ms)")
    ax.set_title("(a) Stage 1: a running kernel stops in\n"
                 "      ~30 µs instead of running on for ms")

    # (b, c) stage 1b: slot p99.9 at T = 1 ms and 0.5 ms
    names = [("free", "Unmanaged", FREE), ("chunk_gate", "Chunk gate", CHUNK),
             ("yield_L1", "Yield, L1", YIELD), ("yield_L2k4", "Yield, k4", YIELD)]
    for ax, T, tag in ((axes[0, 1], 1000.0, "(b)"), (axes[0, 2], 500.0, "(c)")):
        runs = {r["cond"]: r for r in s1b["runs"] if r["period_us"] == T}
        vals = [runs[c]["response_us"]["p99.9"] for c, _, _ in names]
        mx = [runs[c]["response_us"]["max"] for c, _, _ in names]
        hbars(ax, [n for _, n, _ in names], vals, [col for _, _, col in names],
              lambda v: f"{v:,.0f}", log=True, maxes=mx, xlim=(60, 2e5))
        alone = runs["alone"]["response_us"]["p99.9"]
        ax.axvline(alone, color=REF, linestyle=":", linewidth=1.5)
        ax.axvline(T, color=INK, linestyle="--", linewidth=1.2)
        miss = {c: runs[c]["miss_at_T"] for c, _, _ in names}
        ax.set_xlabel(f"slot response time, p99.9 (µs, log)\n"
                      f"dotted: slot alone ({alone:.0f} µs)   dashed: deadline T")
        ax.set_title(f"{tag} Stage 1b: slot latency, T = {T / 1000:g} ms\n"
                     f"      misses: {miss['free']:,} unmanaged, 0 gated")

    # (d) stage 1b: AI throughput
    ax = axes[1, 0]
    labels, vals, cols = [], [], []
    for T in (1000.0, 500.0):
        runs = {r["cond"]: r for r in s1b["runs"] if r["period_us"] == T}
        for c, n, col in names:
            labels.append(f"{n}, {T / 1000:g} ms")
            vals.append(runs[c]["ai_tflops"])
            cols.append(col)
    hbars(ax, labels, vals, cols, lambda v: f"{v:.0f}", xlim=(0, 200))
    ax.set_xlabel("AI matmul throughput while co-located (TFLOPS)")
    ax.set_title("(d) Stage 1b: the price in AI throughput\n      (unmanaged = no protection)")

    # (e) stage 2: stop latency, generated vs hand-written
    ax = axes[1, 1]
    lm, la = s2["latency"]["matmul"], s2["latency"]["attention"]
    rows = [("Matmul, hand-written, k4", lm["hand_k4"]["latency_us"], REF),
            ("Matmul, generated, k4", lm["gen_k4"]["latency_us"], YIELD),
            ("Matmul, generated, k16", lm["gen_k16"]["latency_us"], YIELD),
            ("Attention, generated, k4", la["gen_k4"]["latency_us"], YIELD),
            ("Attention, generated, k16", la["gen_k16"]["latency_us"], YIELD)]
    hbars(ax, [r[0] for r in rows], [r[1]["p99"] for r in rows], [r[2] for r in rows],
          lambda v: f"{v:.0f}", maxes=[r[1]["max"] for r in rows], xlim=(0, 260))
    ax.set_xlabel("stop latency, p99 (µs)")
    ax.set_title("(e) Stage 2: generated kernels stop as\n      fast as the hand-written one")

    # (f) stage 2: throughput cost, median and range over 7 rounds
    ax = axes[1, 2]
    mm, at = ovr["matmul 8192x8192x4096"], ovr["attention 4x16x4096x64"]
    rows = [("Matmul, hand-written, k4", mm["hand_k4"], REF),
            ("Matmul, generated, k4", mm["gen_k4"], YIELD),
            ("Matmul, generated, k16", mm["gen_k16"], YIELD),
            ("Attention, generated, k4", at["gen_k4"], YIELD),
            ("Attention, generated, k16", at["gen_k16"], YIELD)]
    y = list(range(len(rows)))[::-1]
    med = [r[1]["pct_vs_original_median"] for r in rows]
    ax.barh(y, med, color=[r[2] for r in rows], height=0.62, edgecolor="white", linewidth=2)
    for yi, (_, d, _) in zip(y, rows):
        ax.plot([d["pct_min"], d["pct_max"]], [yi, yi], color=INK, linewidth=1.3)
        ax.text(d["pct_max"] + 2, yi, f"+{d['pct_vs_original_median']:.0f} %", va="center",
                fontsize=8.5, color=INK)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.axvline(0, color=INK, linewidth=0.8)
    ax.set_xlim(-10, 105)
    style(ax)
    ax.set_xlabel("slowdown vs original kernel (%)\nbar: median, line: range of 7 rounds")
    ax.set_title("(f) Stage 2: throughput cost of\n      being yieldable")

    out = os.path.join(RES, "summary.png")
    fig.savefig(out, dpi=150)
    print("wrote", os.path.relpath(out))


if __name__ == "__main__":
    main()
