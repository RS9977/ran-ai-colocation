"""The six figures of DESIGN 6.2.

Imported only after the last block, never in a measuring process.
"""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .analysis import _load_run, derive, reference, summarize_block  # noqa: E402

# Colour follows the mode (fixed order, never cycled).
MODE_COLORS = {"alone": "#257de0", "naive": "#f47230", "naive_xproc": "#00b894",
               "prio": "#f2a600", "chunk": "#ee7fac", "static_tdm": "#008a17",
               "slotguard": "#6a4ce2", "ai_alone": "#7f7f7f", "chunk_prio": "#ec4647",
               "slotguard_auto": "#9c9c9c"}
DEMO_MODES = ["alone", "naive", "naive_xproc", "prio", "chunk", "static_tdm", "slotguard"]
INK, GRID = "#333333", "#e3e3e3"


def _style(ax):
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def _suffix(info) -> str:
    if info.get("simulated"):
        return " (SIMULATED)"
    if info.get("demo"):
        return " (demo, not valid for claims)"
    return ""


class _RunData:
    def __init__(self, run_dir):
        self.run_dir = run_dir
        self.blocks, self.calib, self.meta = _load_run(run_dir)
        meta = self.meta or {}
        self.info = {"simulated": meta.get("simulated", False), "demo": meta.get("demo", False)}
        self.ref = reference(self.blocks)
        self.rows = [summarize_block(b, self.ref) for b in self.blocks]
        self.tenant = meta.get("tenant", "")

    def blocks_of(self, mode=None, cond=None, pattern="U", soak=False):
        out = []
        for b, r in zip(self.blocks, self.rows):
            if mode and b.meta.get("mode") != mode:
                continue
            if cond and b.meta.get("cond_id") != cond:
                continue
            if pattern and b.meta.get("pattern", "U") != pattern:
                continue
            if bool(b.meta.get("soak")) != soak:
                continue
            out.append((b, r))
        return out

    def demo_cond(self, mode):
        """The cond_id used for a mode in the demo figure (chunk: middle rung; slotguard: b0)."""
        if mode == "chunk":
            rungs = (self.calib or {}).get("rungs") or []
            if rungs:
                return f"chunk-r{rungs[len(rungs) // 2]}"
        if mode == "slotguard":
            return "slotguard-b0"
        return mode


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def _num(v):
    return float(v) if v not in ("", None) else np.nan


def _mean(vals) -> float:
    a = np.asarray([v for v in vals if np.isfinite(v)], dtype=float)
    return float(a.mean()) if a.size else np.nan


def plot_demo(rd: _RunData, out):
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6))
    T = rd.calib["timing"]
    D, Dt = T["deadline_us"], T["tight_deadline_us"]
    labels, m_d, m_t, norms = [], [], [], []
    ax = axs[0]
    for mode in DEMO_MODES:
        items = rd.blocks_of(cond=rd.demo_cond(mode))
        if not items:
            continue
        R = np.concatenate([derive(b).R[derive(b).measured] for b, _ in items])
        if R.size == 0:
            continue
        x = np.sort(np.where(np.isfinite(R), R, np.nanmax(R[np.isfinite(R)], initial=D) * 2))
        ccdf = 1.0 - np.arange(x.size) / x.size
        ax.step(x, ccdf, where="post", color=MODE_COLORS[mode], linewidth=2, label=mode)
        n = sum(int(r["n_slots"] or 0) for _, r in items)
        labels.append(mode)
        m_d.append(sum(int(r["n_miss"] or 0) for _, r in items) / max(n, 1))
        m_t.append(sum(int(r["n_miss_tight"] or 0) for _, r in items) / max(n, 1))
        norms.append(_mean([_num(r["ai_norm"]) for _, r in items]))
    if not labels:
        plt.close(fig)
        return None
    bound = rd.calib["c_hat_us"] + rd.calib["j_hat_us"]
    for v, lab, ls in ((bound, "bound C_hat + J_hat", ":"), (D, "D", "--"), (Dt, "D'", "-.")):
        ax.axvline(v, color=INK, linestyle=ls, linewidth=1)
        ax.text(v, 1.02, lab, rotation=90, va="bottom", ha="center", fontsize=7, color=INK,
                transform=ax.get_xaxis_transform())
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("response time R (us)")
    ax.set_ylabel("P(R > x)")
    ax.legend(fontsize=7, frameon=False)
    _style(ax)
    ax = axs[1]
    y = np.arange(len(labels))
    floor = 1e-7
    ax.barh(y - 0.2, np.maximum(m_d, floor), height=0.38, color="#257de0", label="at D")
    ax.barh(y + 0.2, np.maximum(m_t, floor), height=0.38, color="#f47230", label="at D'")
    ax.set_yticks(y, labels)
    ax.set_xscale("log")
    ax.set_xlim(floor, 1.5)
    ax.set_xlabel("miss rate (zero drawn at 1e-7)")
    ax.legend(fontsize=7, frameon=False)
    _style(ax)
    ax = axs[2]
    ax.barh(y, np.nan_to_num(norms), color=[MODE_COLORS[m] for m in labels], height=0.6)
    if rd.ref.get("c_ran_us") is not None:
        ceil_ = 1 - rd.ref["c_ran_us"] / T["period_us"]
        ax.axvline(ceil_, color=INK, linestyle="--", linewidth=1)
        ax.text(ceil_, 1.02, "ceiling 1 - C_ran/T", ha="center", fontsize=7, color=INK,
                transform=ax.get_xaxis_transform())
    ax.set_yticks(y, labels)
    ax.set_xlabel("normalised AI throughput")
    _style(ax)
    fig.suptitle(f"{rd.tenant}: response time, misses and AI throughput per mode{_suffix(rd.info)}")
    return _save(fig, os.path.join(out, "demo.png"))


def plot_timeline(rd: _RunData, out):
    pairs = [(m, rd.blocks_of(cond=c)) for m, c in (("naive", "naive"),
                                                    ("slotguard", "slotguard-b0"))]
    pairs = [(m, it) for m, it in pairs if it]
    if not pairs:
        return None
    fig, axs = plt.subplots(len(pairs), 1, figsize=(12, 1.9 * len(pairs) + 0.6), squeeze=False)
    T = rd.calib["timing"]["period_us"]
    for ax, (mode, items) in zip(axs[:, 0], pairs):
        b = items[0][0]
        a = b.arrays
        k0 = int(np.argmax(a["s_warmup"] == 0)) if a["s_warmup"].size else 0
        t_lo, t_hi = k0 * T, (k0 + 20) * T
        for k in range(k0, min(k0 + 20, a["s_release_ns"].size)):
            s, e = a["s_submit_done_ns"][k] / 1e3, a["s_done_ns"][k] / 1e3
            if e < 0:
                e = t_hi
            ax.broken_barh([(s, max(e - s, 1))], (1.1, 0.8), color=MODE_COLORS["alone"])
            ax.axvline(a["s_release_ns"][k] / 1e3, color=GRID, linewidth=0.8, zorder=0)
        ci, cd = a["c_issue_ns"] / 1e3, a["c_done_ns"] / 1e3
        sel = a["c_rung"] != 0                    # keep-alive filler chunks are not AI work
        sel &= (cd < 0) | (cd >= t_lo)
        sel &= ci <= t_hi
        for s, e in zip(ci[sel], cd[sel]):
            e = t_hi if e < 0 else e
            ax.broken_barh([(s, max(e - s, 1))], (0.1, 0.8), color=MODE_COLORS[mode])
        ax.set_xlim(t_lo, t_hi)
        ax.set_yticks([0.5, 1.5], ["AI chunks", "RAN slots"])
        ax.set_title(b.meta["cond_id"], fontsize=9, loc="left")
        _style(ax)
    axs[-1, 0].set_xlabel("time since t0 (us)")
    fig.suptitle(f"{rd.tenant}: 20 slots, naive vs slotguard{_suffix(rd.info)}")
    return _save(fig, os.path.join(out, "timeline.png"))


def plot_hol_slope(rd: _RunData, out):
    items = rd.blocks_of(mode="chunk")
    pts = [(r["_median_chunk_us"], _num(r["resp_p999"]), _num(r["resp_max"])) for _, r in items]
    pts = [p for p in pts if np.isfinite(p[0])]
    if len(pts) < 2:
        return None
    x, y999, ymax = (np.array(v, float) for v in zip(*sorted(pts)))
    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    fin = np.isfinite(y999)
    ax.plot(x[fin], y999[fin], "o-", color=MODE_COLORS["chunk"], linewidth=2, markersize=8,
            label="p99.9 response")
    fin = np.isfinite(ymax)
    ax.plot(x[fin], ymax[fin], "s--", color=MODE_COLORS["naive"], linewidth=2, markersize=8,
            label="max response")
    C = rd.ref.get("c_ran_us") or 0.0
    xs = np.linspace(0, x.max(), 50)
    ax.plot(xs, C + xs, color=INK, linestyle=":", linewidth=1, label="y = C_ran + x")
    T = rd.calib["timing"]
    ax.axhline(T["deadline_us"], color=INK, linestyle="--", linewidth=1)
    ax.axhline(T["tight_deadline_us"], color=INK, linestyle="-.", linewidth=1)
    ax.set_xlabel("median AI chunk duration (us)")
    ax.set_ylabel("response time (us)")
    ax.legend(fontsize=8, frameon=False)
    _style(ax)
    ax.set_title(f"{rd.tenant}: head-of-line slope (chunk sweep){_suffix(rd.info)}", fontsize=10)
    return _save(fig, os.path.join(out, "hol_slope.png"))


def plot_pareto(rd: _RunData, out):
    fig, ax = plt.subplots(figsize=(7, 4.8))
    floor = 1e-7
    any_pt = False
    alone = [r for _, r in rd.blocks_of(mode="alone")]
    if alone:
        lo = min(_num(r["miss_ci_lo"]) for r in alone)
        hi = max(_num(r["miss_ci_hi"]) for r in alone)
        ax.axhspan(max(lo, floor), max(hi, floor), color="#cce3fd",
                   label="platform floor (alone CI)")
    for b, r in zip(rd.blocks, rd.rows):
        mode = b.meta.get("mode")
        if mode in ("alone", "ai_alone") or r["miss_rate"] == "" or r["ai_norm"] == "":
            continue
        ax.scatter(_num(r["ai_norm"]), max(_num(r["miss_rate"]), floor), s=40,
                   color=MODE_COLORS.get(mode, INK), edgecolor="white", linewidth=1.5,
                   label=mode)
        any_pt = True
    if not any_pt:
        plt.close(fig)
        return None
    h, lab = ax.get_legend_handles_labels()
    uniq = dict(zip(lab, h))
    ax.legend(uniq.values(), uniq.keys(), fontsize=7, frameon=False)
    ax.set_yscale("log")
    ax.set_xlabel("normalised AI throughput")
    ax.set_ylabel("miss rate at D (zero drawn at 1e-7)")
    _style(ax)
    ax.set_title(f"{rd.tenant}: misses vs AI throughput, all blocks{_suffix(rd.info)}", fontsize=10)
    return _save(fig, os.path.join(out, "pareto.png"))


def plot_bound(rd: _RunData, out):
    items = rd.blocks_of(mode="slotguard")
    if not items:
        return None
    by: dict = {}
    for _, r in items:
        by.setdefault(float(r["beta_us"]), []).append(r)
    betas = sorted(by)
    c, j = rd.calib["c_hat_us"], rd.calib["j_hat_us"]
    bound = [c + b + j for b in betas]
    rmax = [max(_num(r["resp_max"]) for r in by[b]) for b in betas]
    r9999 = [max(_num(r["resp_p9999"]) for r in by[b]) for b in betas]
    norm = [_mean([_num(r["ai_norm"]) for r in by[b]]) for b in betas]
    # Two stacked panels instead of a second y-axis.
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(7, 6.4), sharex=True)
    ax.plot(betas, bound, "o-", color=INK, linewidth=2, markersize=8, label="analytic bound")
    ax.plot(betas, rmax, "s-", color=MODE_COLORS["slotguard"], linewidth=2, markersize=8,
            label="measured max R")
    ax.plot(betas, r9999, "^-", color=MODE_COLORS["chunk"], linewidth=2, markersize=8,
            label="measured p99.99 R")
    ax.axhline(rd.calib["timing"]["deadline_us"], color=INK, linestyle="--", linewidth=1,
               label="D")
    st = rd.blocks_of(mode="static_tdm")
    if st:
        ax.plot([0], [max(_num(r["resp_max"]) for _, r in st)], "D",
                color=MODE_COLORS["static_tdm"],
                markersize=9, label="static_tdm max R")
        ax2.plot([0], [_mean([_num(r["ai_norm"]) for _, r in st])], "D",
                 color=MODE_COLORS["static_tdm"], markersize=9, label="static_tdm")
    ax.set_ylabel("response time (us)")
    ax.legend(fontsize=7, frameon=False)
    _style(ax)
    ax2.plot(betas, norm, "o-", color=MODE_COLORS["slotguard"], linewidth=2, markersize=8,
             label="slotguard")
    if rd.ref.get("c_ran_us") is not None:
        ax2.axhline(1 - rd.ref["c_ran_us"] / rd.calib["timing"]["period_us"], color=INK,
                    linestyle="--", linewidth=1, label="ceiling 1 - C_ran/T")
    ax2.set_xlabel("blocking budget beta (us)")
    ax2.set_ylabel("normalised AI throughput")
    ax2.legend(fontsize=7, frameon=False)
    _style(ax2)
    fig.suptitle(f"{rd.tenant}: bound vs measured response, per beta{_suffix(rd.info)}")
    return _save(fig, os.path.join(out, "bound.png"))


def plot_tradeoff(rd: _RunData, out):
    """AI throughput against R p99.9 (pattern U, regular valid blocks): the chunk sweep, the
    beta sweep with each beta's bound, and single markers for the other modes."""
    def pts(mode, key=None):
        by: dict = {}
        for b, r in rd.blocks_of(mode=mode):
            if not b.meta.get("valid"):
                continue
            k = b.meta.get(key) if key else b.meta.get("cond_id")
            by.setdefault(k, []).append(r)
        out_ = []
        for k, rows in by.items():
            x = _mean([_num(r["ai_norm"]) for r in rows])
            ys = [_num(r["resp_p999"]) for r in rows]
            ys = [v for v in ys if not np.isnan(v)]
            if ys and np.isfinite(x):
                out_.append((k, x, max(ys)))
        return sorted(out_, key=lambda t: float(t[0]) if key else 0.0)

    chunk = pts("chunk", "rung")
    sg = pts("slotguard", "beta_us")
    singles = [(m, pts(m)) for m in ("naive", "prio", "naive_xproc", "static_tdm")]
    singles = [(m, p[0]) for m, p in singles if p]
    allp = [p for p in chunk + sg] + [p for _, p in singles]
    if not allp:
        return None
    c, j = rd.calib["c_hat_us"], rd.calib["j_hat_us"]
    fin = [y for _, _, y in allp if np.isfinite(y)] + [c + float(b) + j for b, _, _ in sg]
    T = rd.calib["timing"]
    fin += [T["deadline_us"]]
    top = 2.0 * max(fin)

    def yv(y):
        return y if np.isfinite(y) else top

    def mk(y, m):
        return m if np.isfinite(y) else "^"

    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    if chunk:
        col = MODE_COLORS["chunk"]
        ax.plot([x for _, x, _ in chunk], [yv(y) for _, _, y in chunk], "-", color=col,
                linewidth=1.5, label="chunk (rung)")
        for k, x, y in chunk:
            ax.plot(x, yv(y), mk(y, "o"), color=col, markersize=7)
            ax.annotate(f"r{int(k)}", (x, yv(y)), textcoords="offset points", xytext=(4, 4),
                        fontsize=7, color=INK)
    if sg:
        col = MODE_COLORS["slotguard"]
        ax.plot([x for _, x, _ in sg], [yv(y) for _, _, y in sg], "-", color=col,
                linewidth=1.5, label="slotguard (beta)")
        for k, x, y in sg:
            ax.plot(x, yv(y), mk(y, "s"), color=col, markersize=7)
            bnd = c + float(k) + j
            ax.plot([x, x], [yv(y), bnd], color=col, linewidth=0.6)
            ax.plot([x - 0.012, x + 0.012], [bnd, bnd], color=col, linewidth=1.5)
            ax.annotate(f"b{int(float(k))}", (x, yv(y)), textcoords="offset points",
                        xytext=(4, -10), fontsize=7, color=INK)
    for m, (_, x, y) in singles:
        ax.plot(x, yv(y), mk(y, "D"), color=MODE_COLORS[m], markersize=8, linestyle="none",
                label=m)
    ax.axhline(T["deadline_us"], color=INK, linestyle="--", linewidth=1, label="D")
    ax.axhline(T["tight_deadline_us"], color=INK, linestyle="-.", linewidth=1, label="D'")
    alone = [_num(r["resp_p999"]) for b, r in rd.blocks_of(mode="alone")
             if b.meta.get("valid")]
    alone = [v for v in alone if np.isfinite(v)]
    if alone:
        ax.axhline(max(alone), color=MODE_COLORS["alone"], linestyle=":", linewidth=1,
                   label="alone p99.9")
    ax.set_yscale("log")
    ax.set_xlabel("normalised AI throughput (mean over blocks)")
    ax.set_ylabel("R p99.9 (us, max over blocks; triangle = inf)")
    ax.legend(fontsize=7, frameon=False)
    _style(ax)
    ax.set_title(f"{rd.tenant}: AI throughput vs RAN p99.9 response{_suffix(rd.info)}",
                 fontsize=10)
    return _save(fig, os.path.join(out, "tradeoff.png"))


FIGURES = (("demo.png", plot_demo), ("timeline.png", plot_timeline),
           ("hol_slope.png", plot_hol_slope), ("pareto.png", plot_pareto),
           ("bound.png", plot_bound), ("tradeoff.png", plot_tradeoff))


def plot_run(run_dir, out_dir=None) -> list[str]:
    out = out_dir or os.path.join(run_dir, "plots")
    os.makedirs(out, exist_ok=True)
    rd = _RunData(run_dir)
    done = []
    for name, fn in FIGURES:
        try:
            p = fn(rd, out) if rd.calib else None
        except Exception as e:  # a figure never breaks a run
            print(f"plot {name} skipped: {type(e).__name__}: {e}")
            continue
        if p:
            done.append(p)
        else:
            print(f"plot {name} skipped: inputs missing")
    return done


def plot_combined(run_dirs, out_dir) -> list[str]:
    paths = []
    for rd in run_dirs:
        sub = os.path.join(out_dir, os.path.basename(os.path.normpath(rd)))
        paths += plot_run(rd, sub)
    return paths
