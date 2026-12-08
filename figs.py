"""Figures and tables for the PRISM revision, drawn from artifacts/*.pt. Every curve is a mean over seeds with its 95%
confidence band (Student t). Colours are a validated colour-blind-safe set; every policy also has its own marker and line
style, so the figures read in greyscale print."""
import math
import os

import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy import stats

ART, OUT = "artifacts", "figures"
ORDER = ("periodic", "fixed", "aoi", "reactive", "dvoi", "prism")
NAMES = {"periodic": "Periodic full-sync [1]", "fixed": "Fixed-radius predictive [3]", "aoi": "Uncertainty-first (AoI) [9]",
         "reactive": "Closed-loop reactive [12]", "dvoi": "Decision-aware VoI", "prism": "PRISM (proposed)"}
SHORT = {"periodic": "Periodic", "fixed": "Fixed-radius", "aoi": "AoI", "reactive": "Reactive", "dvoi": "Decision-aware VoI",
         "prism": "PRISM"}
COLS = {"periodic": "#8c8c8c", "fixed": "#257de0", "aoi": "#f2a600", "reactive": "#2b2b2b", "dvoi": "#008a17", "prism": "#ec4647"}
MK = {"periodic": "s", "fixed": "D", "aoi": "v", "reactive": "x", "dvoi": "o", "prism": "^"}
LS = {"periodic": (0, (5, 2)), "fixed": (0, (1, 1.5)), "aoi": (0, (4, 1.5, 1, 1.5)), "reactive": (0, (2, 2)), "dvoi": (0, (6, 1.5, 1.5, 1.5)),
      "prism": "-"}
LW = {k: 1.8 for k in ORDER} | {"prism": 2.6}
ZO = {k: 3 for k in ORDER} | {"prism": 6}
SLICES = ("URLLC", "eMBB", "mMTC")
SLICE_COL = {"URLLC": "#ec4647", "eMBB": "#257de0", "mMTC": "#008a17"}
INK, INK2, GRID = "#1a1a1a", "#555555", "#e3e3e3"
STYLE = {"font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
         "font.size": 14, "pdf.fonttype": 42, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
         "xtick.labelcolor": INK, "ytick.labelcolor": INK, "axes.linewidth": 1.0, "savefig.bbox": "tight", "savefig.pad_inches": 0.04,
         "legend.frameon": False}
plt.rcParams.update(STYLE)


# ----------------------------------------------------------------------------------------------- helpers
def load(name):
    return torch.load(os.path.join(ART, f"{name}.pt"), weights_only=False)


def ci(x, axis=-1):
    x = np.asarray(x, dtype=float)
    n = x.shape[axis]
    m = x.mean(axis)
    h = stats.t.ppf(0.975, n - 1) * x.std(axis, ddof=1) / math.sqrt(n) if n > 1 else np.zeros_like(m)
    return m, h


def _clean(ax, ygrid=True):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if ygrid:
        ax.yaxis.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)


def _legend(ax_or_fig, keys, ncol=2, **kw):
    h = [Line2D([], [], color=COLS[k], lw=LW[k], ls=LS[k], marker=MK[k], ms=7, mfc="white", mew=1.6) for k in keys]
    return ax_or_fig.legend(h, [NAMES[k] for k in keys], fontsize=11, ncol=ncol, handlelength=2.6, columnspacing=1.2, **kw)


def _line(ax, x, m, h, k, markevery=None, band=True):
    ax.plot(x, m, color=COLS[k], ls=LS[k], lw=LW[k], marker=MK[k], ms=6, mfc="white", mew=1.4, markevery=markevery, zorder=ZO[k])
    if band:
        ax.fill_between(x, m - h, m + h, color=COLS[k], alpha=0.15, lw=0, zorder=ZO[k] - 1)


def _save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=200)
    plt.close(fig)


def _np(t):
    return t.numpy() if torch.is_tensor(t) else np.asarray(t)


# ----------------------------------------------------------------------------------------------- tables
def table_v2(scn="paper"):
    """Table II under v2 rules (LaTeX + text), with the submitted values alongside, and paired PRISM differences."""
    d = load(f"table_{scn}")
    res, n = d["res"], len(d["seeds"])
    cols = [("kerr", "Know. err.", 1, 3), ("overhead", "Overhead", 1, 1), ("success", "Success (\\%)", 100, 1),
            ("silent", "Silent err. (\\%)", 100, 2), ("late", "Late (\\%)", 100, 1), ("latency_ms", "Latency (ms)", 1, 1)]
    lines = ["\\begin{tabular}{|l|" + "c|" * (len(cols) + 3) + "}", "\\hline",
             "Policy & " + " & ".join(c[1] for c in cols) + " & URLLC (\\%) & eMBB (\\%) & mMTC (\\%) \\\\", "\\hline"]
    txt = [f"Table II, v2 rules, scenario '{scn}', {n} seeds, mean +- 95% CI"]
    for p in ORDER:
        r = res[p]
        cells = []
        for k, _, s, dgt in cols:
            m, h = ci(_np(r[k]) * s, 0)
            cells.append(f"{m:.{dgt}f} $\\pm$ {h:.{dgt}f}")
        for j in range(3):
            m, h = ci(_np(r["success_s"][:, j]) * 100, 0)
            cells.append(f"{m:.1f} $\\pm$ {h:.1f}")
        name = NAMES[p] if p != "prism" else "\\textbf{PRISM (proposed)}"
        lines.append(name + " & " + " & ".join(cells) + " \\\\ \\hline")
        txt.append(f"{SHORT[p]:20s} " + " | ".join(c.replace(' $\\pm$ ', '+-') for c in cells))
    lines.append("\\end{tabular}")
    # paired differences (same seeds, same devices and events)
    txt.append("\nPaired difference, baseline minus PRISM (positive = PRISM better), 95% CI")
    for p in ORDER[:-1]:
        for k, s in (("silent", 100), ("late", 100), ("kerr", 1)):
            dlt = _np(res[p][k]) * s - _np(res["prism"][k]) * s
            m, h = ci(dlt, 0)
            txt.append(f"  {SHORT[p]:20s} {k:8s} {m:+.3f} +- {h:.3f}")
    os.makedirs(OUT, exist_ok=True)
    open(os.path.join(OUT, f"table2_v2_{scn}.tex"), "w").write("\n".join(lines))
    open(os.path.join(OUT, f"table2_v2_{scn}.txt"), "w").write("\n".join(txt))
    return "\n".join(txt)


def table_legacy():
    d = load("legacy")
    txt = ["Submitted rules (as in the paper), seeds 400-405: know. err., overhead, success %, latency (steps)"]
    for p, r in d["res"].items():
        txt.append(f"{SHORT[p]:12s} {r['kerr'].mean():.3f} {r['overhead'].mean():5.1f} {100 * r['success'].mean():5.1f} {r['latency'].mean():.3f}")
    s = "\n".join(txt)
    open(os.path.join(OUT, "table2_legacy.txt"), "w").write(s)
    return s


def table_ablation(scn="paper"):
    d = load(f"ablation_{scn}")
    txt = [f"PRISM ablations, scenario '{scn}', {len(d['seeds'])} seeds: silent err %, success %, URLLC success %, know. err."]
    for name, r in d["res"].items():
        a, b, c, e = (ci(_np(r["silent"]) * 100, 0), ci(_np(r["success"]) * 100, 0), ci(_np(r["success_s"][:, 0]) * 100, 0),
                      ci(_np(r["kerr"]), 0))
        txt.append(f"{name:24s} {a[0]:5.2f}+-{a[1]:.2f}  {b[0]:5.1f}+-{b[1]:.1f}  {c[0]:5.1f}+-{c[1]:.1f}  {e[0]:.4f}")
    txt.append("Prediction horizon (steps): silent err %")
    for h, r in d["horizon"].items():
        m, hh = ci(_np(r["silent"]) * 100, 0)
        txt.append(f"  H={h}: {m:.2f}+-{hh:.2f}")
    s = "\n".join(txt)
    open(os.path.join(OUT, f"table_ablation_{scn}.txt"), "w").write(s)
    return s


# ----------------------------------------------------------------------------------------------- figures
def fig_time(scn="paper", smooth=8):
    d = load(f"time_{scn}")
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for k in ORDER:
        s = _np(d["res"][k]["series_kerr"])                           # (S,T)
        if smooth > 1:
            ker = np.ones(smooth) / smooth
            s = np.apply_along_axis(lambda v: np.convolve(v, ker, mode="valid"), 1, s)
        m, h = ci(s, 0)
        t = np.arange(len(m)) + 1
        _line(ax, t, m, h, k, markevery=max(1, len(t) // 8))
    ax.set_xlabel("Time (s)")
    ax.set_ylabel(f"Knowledge error at device locations\n({smooth} s moving average)" if smooth > 1 else "Knowledge error at device locations")
    ax.set_ylim(bottom=0)
    _clean(ax)
    _legend(ax, ORDER, loc="upper center", bbox_to_anchor=(0.5, 1.28))
    _save(fig, f"fig_time_{scn}")


def fig_budget(scn="paper", log=True):
    """Decision failures against total sensing (proactive + verification), one curve per policy."""
    d = load(f"budget_{scn}")
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for k in ("periodic", "fixed", "aoi", "dvoi", "prism"):
        r = d["res"][k]
        x = _np(r["overhead"]).mean(1)
        m, h = ci((1 - _np(r["success"])) * 100, 1)
        o = np.argsort(x)
        _line(ax, x[o], m[o], h[o], k, markevery=max(1, len(x) // 10))
    r = d["res"]["reactive"]
    m, h = ci((1 - _np(r["success"])) * 100, 1)
    ax.errorbar(_np(r["overhead"]).mean(1), m, yerr=h, color=COLS["reactive"], marker=MK["reactive"], ms=9, mew=2, ls="none", zorder=7)
    pb = d["budgets"].index(30) if 30 in d["budgets"] else None
    if pb is not None:
        r = d["res"]["prism"]
        ax.plot(_np(r["overhead"]).mean(1)[pb], (1 - _np(r["success"])).mean(1)[pb] * 100, "o", ms=14, mfc="none", mec=INK, mew=1.2,
                zorder=8)
        ax.annotate("paper budget\n(30 cells/step)", ((_np(r["overhead"]).mean(1)[pb]), (1 - _np(r["success"])).mean(1)[pb] * 100),
                    xytext=(18, 22), textcoords="offset points", fontsize=11, color=INK2,
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    ax.set_xlabel("Sensing overhead (cells sensed per step, verification included)")
    ax.set_ylabel("Failed decisions (%)")
    if log:
        ax.set_yscale("log")
    ax.set_xlim(0, 62)
    _clean(ax)
    _legend(ax, ORDER, loc="upper center", bbox_to_anchor=(0.5, 1.28))
    _save(fig, f"fig_budget_{scn}")


def _sweep_fig(name, xkey, xlabel, scn, metric="success", ylabel="Decision success (%)", keys=ORDER, scale=100, slice_idx=None):
    d = load(f"{name}_{scn}")
    x = np.asarray(d[xkey], dtype=float)
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for k in keys:
        v = _np(d["res"][k][metric if slice_idx is None else metric + "_s"])
        if slice_idx is not None:
            v = v[..., slice_idx]
        m, h = ci(v * scale, 1)
        _line(ax, x, m, h, k, markevery=max(1, len(x) // 8))
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    _clean(ax)
    _legend(ax, keys, loc="upper center", bbox_to_anchor=(0.5, 1.28))
    return fig, ax


def fig_event(scn="paper"):
    fig, ax = _sweep_fig("event", "rates", "Environment dynamics (events per cell per step)", scn)
    _save(fig, f"fig_event_{scn}")


def fig_speed(scn="paper"):
    fig, ax = _sweep_fig("speed", "speeds", "Device speed (m/s)", scn)
    ax.axvline(8.0, color=INK2, lw=0.8, ls=":")
    _save(fig, f"fig_speed_{scn}")


def fig_verify(scn="paper"):
    keys = ("aoi", "reactive", "dvoi", "prism")
    fig, ax = _sweep_fig("verify", "t_verify_ms", "Time to check a region on demand (ms)", scn, ylabel="URLLC decision success (%)",
                         keys=keys, slice_idx=0)
    ax.axvline(10.0, color=INK2, lw=0.8, ls=":")
    ax.text(10.6, 0.55, "URLLC\ndeadline", transform=ax.get_xaxis_transform(), fontsize=11, color=INK2)
    _save(fig, f"fig_verify_{scn}")


def fig_slices(scn="paper"):
    """Per-slice success at the operating point, grouped by slice."""
    d = load(f"table_{scn}")
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    w = 0.13
    for i, k in enumerate(ORDER):
        v = _np(d["res"][k]["success_s"]) * 100
        m, h = ci(v, 0)
        xs = np.arange(3) + (i - 2.5) * w
        ax.bar(xs, m, w * 0.9, color=COLS[k], edgecolor="white", lw=0.8, hatch=None if k == "prism" else None, zorder=3)
        ax.errorbar(xs, m, yerr=h, color=INK, lw=0, elinewidth=1, capsize=2, zorder=4)
    ax.set_xticks(range(3), SLICES)
    ax.set_ylabel("Decision success (%)")
    ax.set_ylim(0, 105)
    _clean(ax)
    _legend(ax, ORDER, loc="upper center", bbox_to_anchor=(0.5, 1.3))
    _save(fig, f"fig_slices_{scn}")


def fig_ablation(scn="paper"):
    d = load(f"ablation_{scn}")
    names = list(d["res"])
    m, h = zip(*[ci(_np(d["res"][n]["silent"]) * 100, 0) for n in names])
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    y = np.arange(len(names))[::-1]
    ax.barh(y, m, 0.6, color=[COLS["prism"] if n == "PRISM" else "#b9b9b9" for n in names], zorder=3)
    ax.errorbar(m, y, xerr=h, color=INK, lw=0, elinewidth=1, capsize=3, zorder=4)
    ax.set_yticks(y, names)
    ax.set_xlabel("Decisions acted on stale knowledge (%)")
    _clean(ax, ygrid=False)
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    _save(fig, f"fig_ablation_{scn}")


def fig_noise(scn="paper"):
    d = load(f"ablation_{scn}")
    x = np.asarray(d["noises"])
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    keys = ("fixed", "dvoi", "prism")
    for k in keys:
        m, h = ci(_np(d["noise"][k]["silent"]) * 100, 1)
        _line(ax, x, m, h, k)
    ax.set_xlabel("Position report error, std (m)")
    ax.set_ylabel("Decisions acted on stale knowledge (%)")
    _clean(ax)
    _legend(ax, keys, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.16))
    _save(fig, f"fig_noise_{scn}")


def _window(s, win):
    """(S,T,...,2) successes/decisions -> windowed success rate (S, T-win+1, ...)."""
    c = np.cumsum(s, axis=1)
    c = np.concatenate([np.zeros_like(c[:, :1]), c], 1)
    w_ = c[:, win:] - c[:, :-win]
    return w_[..., 0] / np.maximum(w_[..., 1], 1)


def fig_operator(scn="paper", win=60):
    """eMBB and URLLC success over time; at mid-run eMBB gets a 10 ms deadline."""
    d = load(f"operator_{scn}")
    T = d["T"]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    sty = {"informed": ("-", 2.4), "not informed": ((0, (4, 2)), 1.8), "aoi": ((0, (1, 1.5)), 1.8)}
    for run, (ls, lw) in sty.items():
        r = _window(_np(d["res"][run]["series_succ_s"]), win) * 100
        t = np.arange(r.shape[1]) + win
        for j, sl in enumerate(SLICES[:2]):
            m, h = ci(r[..., j], 0)
            ax.plot(t, m, color=SLICE_COL[sl], ls=ls, lw=lw, zorder=4)
            if run == "informed":
                ax.fill_between(t, m - h, m + h, color=SLICE_COL[sl], alpha=0.15, lw=0)
    ax.axvline(T // 2, color=INK2, lw=0.8, ls=":")
    ax.text(T // 2 + 6, 0.97, "eMBB deadline 100 ms to 10 ms", transform=ax.get_xaxis_transform(), fontsize=11, color=INK2, va="top")
    h = [Line2D([], [], color=SLICE_COL["URLLC"], lw=2.4), Line2D([], [], color=SLICE_COL["eMBB"], lw=2.4),
         Line2D([], [], color=INK2, lw=2.4), Line2D([], [], color=INK2, lw=1.8, ls=(0, (4, 2))),
         Line2D([], [], color=INK2, lw=1.8, ls=(0, (1, 1.5)))]
    ax.legend(h, ["URLLC", "eMBB", "PRISM, operator intent applied", "PRISM, intent not applied", "AoI"], fontsize=11, ncol=2,
              loc="upper center", bbox_to_anchor=(0.5, 1.3), handlelength=2.4)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel(f"Decision success, {win} s window (%)")
    _clean(ax)
    _save(fig, f"fig_operator_{scn}")


def fig_learning(scn="paper"):
    d = load(f"learning_{scn}")
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    m, h = ci(_np(d["conv"]["series_rate_err"]) * 100, 0)
    t = np.arange(len(m)) + 1
    ax.plot(t, m, color=COLS["prism"], lw=2.4)
    ax.fill_between(t, m - h, m + h, color=COLS["prism"], alpha=0.15, lw=0)
    ax.set_xscale("log")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Event-rate estimation error (%)")
    _clean(ax)
    _save(fig, f"fig_learning_rate_{scn}")

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    sg = np.asarray(d["sigmas"])
    sty = {"learn": (COLS["prism"], "-", "^", "rates learned online"), "true": (INK, (0, (1, 1.5)), "x", "true rates (oracle)"),
           "uniform": ("#8c8c8c", (0, (5, 2)), "s", "rates assumed uniform")}
    for b, mfc in zip(d["budgets"], ("white", None)):
        for m_, (c, ls, mk, lab) in sty.items():
            v = np.stack([_np(d["grid"][(b, s)][m_]["silent"]) for s in d["sigmas"]]) * 100
            m, h = ci(v, 1)
            ax.plot(sg, m, color=c, ls=ls, lw=2.2 if m_ == "learn" else 1.6, marker=mk, ms=7, mfc=mfc or c, mew=1.4)
            ax.fill_between(sg, m - h, m + h, color=c, alpha=0.12, lw=0)
            if m_ == "uniform":
                ax.annotate(f"budget {b}", (sg[-1], m[-1]), xytext=(6, 0), textcoords="offset points", fontsize=11, color=INK2,
                            va="center")
    h = [Line2D([], [], color=c, ls=ls, lw=2, marker=mk, mfc="white") for c, ls, mk, _ in sty.values()]
    ax.legend(h, [v[3] for v in sty.values()], fontsize=11, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.16))
    ax.set_xlabel("Unevenness of event rates across cells ($\\sigma$ of log-rate)")
    ax.set_ylabel("Decisions acted on stale knowledge (%)")
    _clean(ax)
    _save(fig, f"fig_learning_sigma_{scn}")


def _budget_for(r, budgets, target):
    """Smallest mean total overhead at which mean failures fall to the target (linear interpolation); nan if never."""
    x = _np(r["overhead"]).mean(1)
    f = (1 - _np(r["success"])).mean(1) * 100
    for i in range(len(f)):
        if f[i] <= target:
            if i == 0:
                return x[0]
            a = (f[i - 1] - target) / max(f[i - 1] - f[i], 1e-12)
            return x[i - 1] + a * (x[i] - x[i - 1])
    return np.nan


def fig_scale(scn="paper", target=2.0):
    d = load(f"scale_{scn}")
    keys = ("aoi", "dvoi", "prism")
    for dim, xs, xlabel in (("n_dev", d["n_devs"], "Number of devices"), ("grid", d["grids"], "")):
        fig, ax = plt.subplots(figsize=(6.4, 4.0))
        for k in keys:
            y = [_budget_for(d["res"][dim][x][k], None, target) for x in xs]
            ax.plot(xs, y, color=COLS[k], ls=LS[k], lw=LW[k], marker=MK[k], ms=7, mfc="white", mew=1.5, zorder=ZO[k])
        ax.set_xlabel(xlabel if dim == "n_dev" else "Grid side (side$^2$ visibility regions of 100 m; devices scale with area)")
        ax.set_ylabel(f"Sensing for {target:g}% failed decisions\n(cells per step)")
        _clean(ax)
        _legend(ax, keys, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.16))
        _save(fig, f"fig_scale_{dim}_{scn}")


ALL = (fig_time, fig_budget, fig_event, fig_speed, fig_verify, fig_slices, fig_ablation, fig_noise, fig_operator, fig_learning, fig_scale)


def draw_all(scenarios=("paper", "extended")):
    os.makedirs(OUT, exist_ok=True)
    print(table_legacy())
    for scn in scenarios:
        print(table_v2(scn))
        print(table_ablation(scn))
        for f in ALL:
            try:
                f(scn)
            except FileNotFoundError as e:
                print("skipped", f.__name__, scn, e)
