"""Partial yield with a real 5G uplink slot (cuPHY PUSCH receive) next to Qwen2.5 prefill,
from the committed result file (CPU only).

    python bench/make_cuphy_figure.py   ->  results/cuphy_coloc.png
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from make_figure import FREE, INK, INK2, RES, YIELD, hbars  # noqa: E402
from make_llm_figure import PART, miss_bars  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

# GPU-timed release (bench/gpu_timed.py); the host-timed run is kept for its miss counts
CUPHY = os.path.join(RES, "NVIDIA_L40S-20261206-014403", "partial_coloc_llm_cuphy_gpu.json")
HOST = os.path.join(RES, "NVIDIA_L40S-20261206-003010", "partial_coloc_llm_cuphy.json")
CONDS = [("alone", "slot alone (no AI)", FREE), ("whole", "whole-GPU stop", YIELD),
         ("partial_20", "partial, 20 % of SMs", PART), ("partial_40", "partial, 40 % of SMs", PART)]


def main():
    with open(CUPHY) as f:
        d = json.load(f)
    with open(HOST) as f:
        host = {(w["B"], r["period_us"], r["cond"]): r["miss_at_T"]
                for w in json.load(f)["workloads"] for r in w["runs"]}
    wls = sorted(d["workloads"], key=lambda w: -w["B"])
    sl = d["slot"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.6))
    fig.subplots_adjust(left=0.2, right=0.975, top=0.79, bottom=0.07, wspace=0.75, hspace=0.5)
    fig.suptitle("A real 5G uplink slot next to LLM prefill (cuPHY PUSCH receive and "
                 "Qwen2.5-1.5B, NVIDIA L40S)", x=0.015, ha="left", fontsize=14,
                 fontweight="bold", color=INK)
    fig.text(0.015, 0.925,
             f"Slot: NVIDIA cuPHY PUSCH receiver, 100 MHz (273 PRBs), {sl['rx']} rx antennas, "
             f"{sl['layers']} layer, MCS {sl['mcs']} (64-QAM), {sl['tb_bytes']:,} bytes per slot, "
             "~105 µs on the GPU.\n5,000 slots per condition, every transport block checked "
             "(0 failures). GPU-timed release: a gate kernel on the GPU clock raises the AI "
             "stop at the lead\nand starts the slot at its release; the host only queues it "
             "ahead. A slot misses when it finishes after its deadline T.\nIn parentheses: misses "
             "with the host-timed release (from host delays). AI throughput is relative to "
             "cuBLAS/SDPA prefill alone.",
             ha="left", va="top", color=INK2, fontsize=9.5)
    fig.legend(handles=[Patch(color=FREE, label="slot alone"),
                        Patch(color=YIELD, label="whole-GPU stop (k4 stream)"),
                        Patch(color=PART, label="partial yield")],
               loc="upper left", bbox_to_anchor=(0.012, 0.845), ncol=3, frameon=False,
               fontsize=9.5, handlelength=1.2)
    for i, T in enumerate((1000.0, 500.0)):
        labels, misses, cols, tl, tv, tc, hm = [], [], [], [], [], [], []
        for w in wls:
            runs = {r["cond"]: r for r in w["runs"] if r["period_us"] == T}
            for c, name, col in CONDS:
                lab = f"{w['B']} x {w['S']}: {name}"
                labels.append(lab)
                misses.append(runs[c]["miss_at_T"])
                hm.append(host[(w["B"], T, c)])
                cols.append(col)
                if c != "alone":
                    tl.append(lab)
                    tv.append(100 * runs[c]["frac_of_cublas_alone"])
                    tc.append(col)
        n = 5000
        ax = axes[i, 0]
        miss_bars(ax, labels, misses, cols, n)
        for txt, h in zip(ax.texts, hm):
            txt.set_text(f"{txt.get_text()}   (host-timed: {h})")
        ax.set_xlabel(f"slots that missed their deadline (out of {n:,})")
        ax.set_title(f"({'ac'[i]}) Missed slot deadlines, T = {T / 1000:g} ms")
        ax = axes[i, 1]
        hbars(ax, tl, tv, tc, lambda v: f"{v:.0f} %", xlim=(0, 120))
        ax.set_xlabel("AI prefill throughput kept (% of cuBLAS alone)")
        ax.set_title(f"({'bd'[i]}) The price in AI throughput, T = {T / 1000:g} ms")
    out = os.path.join(RES, "cuphy_coloc.png")
    fig.savefig(out, dpi=150)
    print("wrote", os.path.relpath(out))


if __name__ == "__main__":
    main()
