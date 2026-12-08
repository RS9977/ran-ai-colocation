"""Partial pause with a real 5G uplink slot (cuPHY PUSCH receive) next to Qwen2.5 prefill,
from the committed result file (CPU only).

    python bench/make_cuphy_figure.py   ->  results/cuphy_coloc.png
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from make_figure import FREE, INK, INK2, REF, RES, YIELD, hbars  # noqa: E402
from make_llm_figure import PART, miss_bars  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

# gate kernels on the GPU clock (bench/gpu_timed.py) with the memory-bound guard
CUPHY = os.path.join(RES, "NVIDIA_L40S-20261207-032255", "partial_coloc_llm_cuphy_gpu.json")
# no control (the AI never stopped; the slot keeps only its stream priority): a separate
# run of the same code, on a busier node
NONE = os.path.join(RES, "NVIDIA_L40S-20261207-171316", "partial_coloc_llm_cuphy_gpu.json")
CONDS = [("alone", "receiver alone (no LLM)", REF), ("none", "no control", FREE),
         ("whole", "full pause", YIELD),
         ("partial_20", "partial pause, 20 % of SMs", PART),
         ("partial_40", "partial pause, 40 % of SMs", PART)]


def fmt_us(v):
    return f"{v:,.0f} µs" if v < 10_000 else f"{v / 1000:,.0f} ms"


def main():
    with open(CUPHY) as f:
        d = json.load(f)
    with open(NONE) as f:
        nc = {(w["B"], r["period_us"]): r for w in json.load(f)["workloads"]
              for r in w["runs"] if r["cond"] == "none"}
    for w in d["workloads"]:
        w["runs"] += [nc[(w["B"], T)] for T in (1000.0, 500.0)]
    wls = sorted(d["workloads"], key=lambda w: -w["B"])
    sl = d["slot"]
    fig, axes = plt.subplots(2, 3, figsize=(19, 11))
    fig.subplots_adjust(left=0.155, right=0.985, top=0.79, bottom=0.07, wspace=0.62, hspace=0.5)
    fig.suptitle("A real 5G uplink slot next to LLM prefill (cuPHY PUSCH receive and "
                 "Qwen2.5-1.5B, NVIDIA L40S)", x=0.015, ha="left", fontsize=14,
                 fontweight="bold", color=INK)
    fig.text(0.015, 0.925,
             f"Slot: NVIDIA cuPHY PUSCH receiver, 100 MHz (273 PRBs), {sl['rx']} rx antennas, "
             f"{sl['layers']} layer, MCS {sl['mcs']} (64-QAM), {sl['tb_bytes']:,} bytes per slot, "
             "~105 µs on the GPU.\n5,000 slots per condition, every transport block checked "
             "(0 failures). A gate kernel, queued about two slots ahead, waits on the GPU clock, "
             "pauses the LLM shortly\nbefore the slot and starts the receiver at the slot "
             "start. A slot misses when it finishes after its deadline T.\nNo control: the same "
             "LLM is never paused; the receiver keeps only its high-priority stream (separate "
             "run, busier node). Response = slot finish minus its release\n(bar: p99, tick: worst "
             "of 5,000; log scale). LLM throughput is relative to the LLM alone in PyTorch.",
             ha="left", va="top", color=INK2, fontsize=9.5)
    fig.legend(handles=[Patch(color=REF, label="receiver alone"),
                        Patch(color=FREE, label="no control"),
                        Patch(color=YIELD, label="full pause"),
                        Patch(color=PART, label="partial pause")],
               loc="upper left", bbox_to_anchor=(0.012, 0.845), ncol=4, frameon=False,
               fontsize=9.5, handlelength=1.2)
    for i, T in enumerate((1000.0, 500.0)):
        labels, misses, cols, tl, tv, tc, p99, mx = [], [], [], [], [], [], [], []
        for w in wls:
            runs = {r["cond"]: r for r in w["runs"] if r["period_us"] == T}
            for c, name, col in CONDS:
                lab = f"{w['B']} x {w['S']}: {name}"
                labels.append(lab)
                misses.append(runs[c]["miss_at_T"])
                p99.append(runs[c]["response_us"]["p99"])
                mx.append(runs[c]["response_us"]["max"])
                cols.append(col)
                if c != "alone":
                    tl.append(lab)
                    tv.append(100 * runs[c]["frac_of_cublas_alone"])
                    tc.append(col)
        n = 5000
        ax = axes[i, 0]
        miss_bars(ax, labels, misses, cols, n)
        ax.set_xlabel(f"slots that missed their deadline (out of {n:,})")
        ax.set_title(f"({'ad'[i]}) Missed slot deadlines, T = {T / 1000:g} ms")
        ax = axes[i, 1]
        hbars(ax, labels, p99, cols, fmt_us, log=True, maxes=mx, xlim=(50, 2e6))
        ax.grid(axis="x", which="minor", visible=False)
        for txt in ax.texts:                    # a label past 100 ms goes inside its bar
            x, yv = txt.get_position()
            if x > 1e5:
                txt.set_position((x / 1.6, yv))
                txt.set_ha("right")
        ax.axvline(T, color=INK, lw=1.2, ls="--")
        ax.text(T * 1.08, -0.95, "deadline T", ha="left", va="center", color=INK,
                fontsize=9)
        ax.set_ylim(-1.4, len(labels) - 0.5)
        ax.set_xlabel("slot response time (µs, log scale)")
        ax.set_title(f"({'be'[i]}) Slot response time, T = {T / 1000:g} ms")
        ax = axes[i, 2]
        hbars(ax, tl, tv, tc, lambda v: f"{v:.0f} %", xlim=(0, 120))
        ax.set_xlabel("LLM throughput kept (% of the LLM alone in PyTorch)")
        ax.set_title(f"({'cf'[i]}) The price in LLM throughput, T = {T / 1000:g} ms")
    out = os.path.join(RES, "cuphy_coloc.png")
    fig.savefig(out, dpi=150)
    print("wrote", os.path.relpath(out))


if __name__ == "__main__":
    main()
