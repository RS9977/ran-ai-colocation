"""LLM co-location figure (steps 2, 2b and partial yield) from the committed result
files (CPU only).

    python bench/make_llm_figure.py   ->  results/llm_coloc.png
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from make_figure import CHUNK, FREE, INK, INK2, REF, RES, YIELD, hbars, style  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

COLOC = os.path.join(RES, "NVIDIA_L40S-20261205-155550", "llm_coloc.json")
PARTIAL = os.path.join(RES, "NVIDIA_L40S-20261205-194417", "partial_coloc_llm.json")
PART = "#b0418f"            # partial yield (validated against the other four for CVD)
ROWS = [("free", "Unmanaged", FREE), ("chunk_gate", "Chunk gate", CHUNK),
        ("yield_k4", "Yield gate, host-gated", REF),
        ("pre_L1", "Stoppable stream, L1", YIELD), ("pre_k16", "Stoppable stream, k16", YIELD),
        ("pre_k4", "Stoppable stream, k4", YIELD),
        ("partial_20", "Partial yield, 20 % of SMs", PART),
        ("partial_40", "Partial yield, 40 % of SMs", PART)]


def miss_bars(ax, labels, misses, colors, n):
    """Missed deadlines on a linear axis; a zero gets a bold label instead of a bar."""
    y = list(range(len(labels)))[::-1]
    ax.barh(y, misses, color=colors, height=0.62, edgecolor="white", linewidth=2)
    ax.set_yticks(y, labels)
    ax.set_xlim(0, n * 1.25)
    ax.set_xticks(range(0, n + 1, 1000))
    for yi, v in zip(y, misses):
        if v == 0:
            txt, weight = "0 missed", "bold"
        else:
            txt, weight = f"{v:,} missed ({100 * v / n:.0f} %)" if v > n / 100 else \
                f"{v:,} missed", "normal"
        ax.text(max(v, 0) + 0.015 * n * 1.25, yi, txt, va="center", ha="left", color=INK,
                fontsize=9, fontweight=weight,
                bbox=dict(facecolor="white", edgecolor="none", pad=1.0))
    style(ax, False)


def main():
    with open(COLOC) as f:
        d = json.load(f)
    w = next(x for x in d["workloads"] if x["B"] == 4)
    with open(PARTIAL) as f:
        pw = next(x for x in json.load(f)["workloads"] if x["B"] == 4)
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.6))
    fig.subplots_adjust(left=0.17, right=0.975, top=0.78, bottom=0.07, wspace=0.62,
                        hspace=0.5)
    fig.suptitle("A periodic slot next to real LLM prefill (Qwen2.5-1.5B, 4 x 2048 tokens, "
                 "NVIDIA L40S)", x=0.015, ha="left", fontsize=14, fontweight="bold", color=INK)
    fig.text(0.015, 0.915,
             "5,000 slots per condition. AI throughput is relative to cuBLAS/SDPA prefill "
             f"alone ({w['alone_passes_per_s']['torch'] * w['tokens_per_pass']:,.0f} tokens/s)."
             " A slot misses when it finishes after its deadline T."
             "\nHost-gated: ops admitted by duration bounds, only the op crossing the stop "
             "point is paused. Stoppable stream: every op checks the stop flag, nothing is "
             "predicted.\nPartial yield: k4 stream; only the programs on the freed SMs stop "
             "(a whole-GPU stop when the LM head or the activation may run; that was "
             "nearly every slot here).",
             ha="left", va="top", color=INK2, fontsize=9.5)
    fig.legend(handles=[Patch(color=FREE, label="AI not managed"),
                        Patch(color=CHUNK, label="chunk gate (offline duration bounds)"),
                        Patch(color=REF, label="yield gate, host-gated (step 2)"),
                        Patch(color=YIELD, label="stoppable op stream (step 2b)"),
                        Patch(color=PART, label="partial yield")],
               loc="upper left", bbox_to_anchor=(0.012, 0.85), ncol=5, frameon=False,
               fontsize=9.5, handlelength=1.2)
    for i, T in enumerate((1000.0, 500.0)):
        runs = {r["cond"]: r for r in w["runs"] if r["period_us"] == T}
        runs.update({r["cond"]: r for r in pw["runs"]
                     if r["period_us"] == T and r["cond"].startswith("partial")})
        labels = [n for _, n, _ in ROWS]
        cols = [c for _, _, c in ROWS]
        ax = axes[i, 0]
        n = runs["free"]["n"]
        miss_bars(ax, labels, [runs[c]["miss_at_T"] for c, _, _ in ROWS], cols, n)
        ax.set_xlabel(f"slots that missed their deadline (out of {n:,})")
        ax.set_title(f"({'ac'[i]}) Missed slot deadlines, T = {T / 1000:g} ms")
        ax = axes[i, 1]
        vals = [100 * runs[c]["frac_of_cublas_alone"] for c, _, _ in ROWS]
        hbars(ax, labels, vals, cols, lambda v: f"{v:.0f} %", xlim=(0, 120))
        ax.set_xlabel("AI prefill throughput kept (% of cuBLAS alone)")
        ax.set_title(f"({'bd'[i]}) The price in AI throughput, T = {T / 1000:g} ms")
    out = os.path.join(RES, "llm_coloc.png")
    fig.savefig(out, dpi=150)
    print("wrote", os.path.relpath(out))


if __name__ == "__main__":
    main()
