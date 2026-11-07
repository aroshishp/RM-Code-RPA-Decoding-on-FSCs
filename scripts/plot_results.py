"""Generate all figures and summary tables from results/*.json.

Usage:  python scripts/plot_results.py
Writes results/figures/*.png and results/summary.md.  Missing result files are
skipped, so this can be run while experiments are still in progress.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from rmfsc.rm import rm_dimension  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = RES / "figures"

# ---------------------------------------------------------------- style tokens
SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]

# colour follows the receiver (entity), never its rank in a given plot
SERIES = {
    "PKCR scramble b=4 + RPA": dict(color=SLOTS[0], marker="o", label="PKCR scrambling (b=4) + RPA"),
    "Turbo-EQ + interleaver": dict(color=SLOTS[1], marker="s", label="Turbo-EQ (BCJR + RPA-list) + interleaver"),
    "Interleaver + RPA": dict(color=SLOTS[2], marker="^", label="Random interleaver + RPA"),
    "Interleaver + RPA-list4": dict(color=SLOTS[3], marker="v", label="Random interleaver + RPA-list(4)"),
    "Naive (natural order)": dict(color=SLOTS[4], marker="D", label="Naive RPA (natural order)"),
    "Genie CSI + interleaver": dict(color=SLOTS[5], marker="P", label="Genie state + interleaver + RPA"),
    "RPA on BSC(eps_bar) [memoryless ref.]": dict(color=INK2, marker="X", ls=":",
                                                  label="RPA on memoryless BSC(ε̄) (reference)"),
}
ORDER = list(SERIES)

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK, "axes.titlecolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "grid.linestyle": "-", "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 9.5, "axes.titlesize": 10.5, "axes.titleweight": "bold",
    "legend.frameon": False, "legend.fontsize": 8.5, "lines.linewidth": 1.6,
    "lines.markersize": 6.5, "figure.dpi": 110, "savefig.dpi": 160,
})


def load(name):
    p = RES / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def yval(pt):
    """BLER, or the 95% upper bound if no errors were seen."""
    return (pt["bler"], True) if pt["errors"] > 0 else (pt["bler_hi"], False)


def plot_series(ax, xs, pts, style, label=None, errorbars=True, bridge=True):
    """BLER points with 95% CIs.  Lines join measured points only; zero-error points are
    upper bounds (hollow).  ``bridge=False`` breaks the line at a zero-error point instead
    of drawing it across."""
    xs = np.asarray(xs, float)
    ys = np.array([yval(p)[0] for p in pts])
    solid = np.array([yval(p)[1] for p in pts])
    kw = dict(color=style["color"], ls=style.get("ls", "-"), lw=1.6)
    if bridge:
        ax.plot(xs[solid], ys[solid], **kw, label=None)
    else:
        ax.plot(xs, np.where(solid, ys, np.nan), **kw, label=None)
    if errorbars:
        lo = np.array([p["bler_lo"] for p in pts])
        hi = np.array([p["bler_hi"] for p in pts])
        ax.vlines(xs[solid], lo[solid], hi[solid], color=style["color"], lw=0.8, alpha=0.6)
    mk = dict(marker=style["marker"], ms=style.get("ms", plt.rcParams["lines.markersize"]))
    ax.plot(xs[solid], ys[solid], ls="none", **mk, color=style["color"],
            mec=SURFACE, mew=1.0, label=label)
    if (~solid).any():
        ax.plot(xs[~solid], ys[~solid], ls="none", **mk, mfc="none",
                mec=style["color"], mew=1.2)


def ref_line(ax, x, text, y_frac=0.03, ls="--"):
    """Dashed vertical threshold (a capacity), labelled near the bottom of the axes."""
    ax.axvline(x, color=INK2, lw=0.9, ls=ls, zorder=0)
    ax.text(x, y_frac, f"{text} ", transform=ax.get_xaxis_transform(), rotation=90,
            va="bottom", ha="right", fontsize=7.5, color=INK2)


def data_floor(axes):
    """Lower y-limit (a power of ten) covering every positive point on the axes."""
    ys = [y for ax in np.atleast_1d(axes).ravel() for ln in ax.get_lines()
          for y in np.asarray(ln.get_ydata(), float) if np.isfinite(y) and y > 0]
    return 10.0 ** np.floor(np.log10(min(ys) * 0.7)) if ys else 1e-5


def finish_log(ax, ylo=None):
    ax.set_yscale("log")
    ax.set_ylim(data_floor(ax) if ylo is None else ylo, 1.3)


def legend_below(fig, handles_labels, ncol=3):
    h, lab = list(handles_labels[0]), list(handles_labels[1])
    if any(ln.get_markerfacecolor() == "none" for ax in fig.axes for ln in ax.get_lines()):
        h.append(plt.Line2D([], [], ls="none", marker="o", mfc="none", mec=INK2, mew=1.2))
        lab.append("hollow marker: 0 errors seen (plotted at 95% upper bound)")
    fig.legend(h, lab, loc="lower center", ncol=ncol, bbox_to_anchor=(0.5, -0.01))


def collect_handles(axes):
    seen = {}
    for ax in np.atleast_1d(axes).ravel():
        for h, lab in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(lab, h)
    order = [SERIES[k]["label"] for k in ORDER if SERIES[k]["label"] in seen]
    order += [k for k in seen if k not in order]
    return [seen[k] for k in order], order


# ======================================================================= E1
def fig_rates(e1):
    sev = e1["severity"]
    pb = [s["pi_b"] for s in sev]
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    lines = [("C_csi", "State known at receiver  $C_{\\rm CSI}$", SLOTS[5], "P"),
             ("C_sym", "Symmetric capacity  $C_{\\rm sym}$", SLOTS[1], "s"),
             (16, "Block rate $C_{16}$ (Pfister et al., b=16)", SLOTS[0], "o"),
             (4, "Block rate $C_{4}$ (b=4)", SLOTS[2], "^"),
             ("C_iid", "Memoryless (bitwise) rate $C_{\\rm iid}=1-h(\\bar\\varepsilon)$", SLOTS[4], "D")]
    for key, lab, col, mk in lines:
        ys = [s["C_b"][str(key)] if isinstance(key, int) else s[key] for s in sev]
        ax.plot(pb, ys, color=col, marker=mk, mec=SURFACE, label=lab)
    ax.set_xlabel("Fraction of time in the Bad state, Pr(Bad)")
    ax.set_ylabel("Rate (bits / channel use)")
    ax.set_title("Information rates vs channel severity\n"
                 "Gilbert–Elliott, mean burst 10, ε_G = 0.005, ε_B = 0.5", fontsize=10)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG / "rates_vs_severity.png")
    plt.close(fig)


# ======================================================================= E2
def fig_bler_vs_rate(e2, e1, chan):
    pts = [p for p in e2 if p.get("tag") == chan]
    if not pts:
        return
    by = defaultdict(list)
    for p in pts:
        by[(p["scheme"]["name"], p["m"])].append(p)
    ms = sorted({p["m"] for p in pts})
    fig, axes = plt.subplots(1, len(ms), figsize=(4.1 * len(ms), 4.3), sharey=True)
    axes = np.atleast_1d(axes)
    rates = e1["channels"][chan] if e1 else None
    for ax, m in zip(axes, ms):
        for name in ORDER:
            lst = sorted(by.get((name, m), []), key=lambda q: q["rate"])
            if lst:
                plot_series(ax, [q["rate"] for q in lst], lst, SERIES[name], SERIES[name]["label"])
        if rates:
            ref_line(ax, rates["C_iid"], "$C_{\\rm iid}$")
            ref_line(ax, rates["C_sym"], "$C_{\\rm sym}$")
            ref_line(ax, rates["C_csi"], "$C_{\\rm CSI}$", ls=":")
        ax.set_title(f"n = {2**m}  (m = {m})")
        ax.set_xlabel("Code rate R = k/n")
        ax.set_xlim(0, 1)
    floor = data_floor(axes)
    for ax, m in zip(axes, ms):
        finish_log(ax, floor)
        for q in sorted(by.get((ORDER[0], m), []), key=lambda q: q["rate"]):
            ax.annotate(f"RM({q['r']},{m})", (q["rate"], 1.12), fontsize=7, color=MUTED,
                        ha="center", annotation_clip=False)
    axes[0].set_ylabel("Block error rate")
    spec = pts[0]["channel"]
    fig.suptitle(f"BLER vs rate, Gilbert–Elliott channel {chan}: Pr(Bad)={spec['pi_b']}, "
                 f"mean burst {spec['burst']}, ε_G={spec['eps_g']}, ε_B={spec['eps_b']}",
                 fontsize=10.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    legend_below(fig, collect_handles(axes), ncol=3)
    fig.savefig(FIG / f"bler_vs_rate_{chan}.png", bbox_inches="tight")
    plt.close(fig)


# ======================================================================= E3
def fig_severity(e3):
    by = defaultdict(list)
    for p in e3:
        by[(p["scheme"]["name"], p["r"], p["m"])].append(p)
    codes = sorted({(p["r"], p["m"]) for p in e3}, key=lambda c: (c[1], c[0]))
    nc = min(3, len(codes))
    nr = int(np.ceil(len(codes) / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(4.4 * nc, 3.9 * nr), sharex=True)
    axes = np.atleast_2d(axes)
    for ax, (r, m) in zip(axes.ravel(), codes):
        for name in ORDER:
            lst = sorted(by.get((name, r, m), []), key=lambda q: q["pi_b"])
            if lst:
                plot_series(ax, [q["pi_b"] for q in lst], lst, SERIES[name], SERIES[name]["label"])
        k = rm_dimension(m, r)
        ax.set_title(f"RM({r},{m}):  n={2**m}, k={k}, R={k / 2**m:.3f}")
        finish_log(ax)
        ax.set_xlabel("Fraction of time in the Bad state, Pr(Bad)")
    for row in axes:
        row[0].set_ylabel("Block error rate")
    for ax in axes.ravel()[len(codes):]:
        ax.set_visible(False)
    fig.suptitle("BLER vs channel severity (mean burst 10, ε_G=0.005, ε_B=0.5)",
                 fontsize=10.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    legend_below(fig, collect_handles(axes), ncol=3)
    fig.savefig(FIG / "bler_vs_severity.png", bbox_inches="tight")
    plt.close(fig)


# ======================================================================= E4
def _dot_panel(ax, names, vals, colors):
    y = np.arange(len(names))[::-1]
    for yi, v, c in zip(y, vals, colors):
        val, solid = yval(v)
        ax.hlines(yi, v["bler_lo"], v["bler_hi"], color=c, lw=1.0, alpha=0.7)
        ax.plot(val, yi, marker="o", color=c, mfc=c if solid else "none", mec=c if not solid else SURFACE)
    ax.set_yticks(y, names)
    ax.set_xscale("log")
    ax.grid(axis="y", visible=False)


def fig_ablations(e4):
    by = defaultdict(dict)
    for p in e4:
        by[(p["tag"], p["r"], p["m"])][p["scheme"]["name"]] = p
    codes = sorted({(p["r"], p["m"]) for p in e4})
    # scramble: BLER vs b, one series per mode
    if any(k[0] == "scramble" for k in by):
        fig, axes = plt.subplots(1, len(codes), figsize=(4.6 * len(codes), 3.8), sharey=False)
        for ax, (r, m) in zip(np.atleast_1d(axes), codes):
            d = by.get(("scramble", r, m), {})
            for i, mode in enumerate(("none", "beta", "affine")):
                bs = [b for b in (1, 2, 4, 8) if f"PKCR b={b} {mode}" in d]
                if bs:
                    st = dict(color=SLOTS[[2, 3, 0][i]], marker="^vo"[i])
                    plot_series(ax, bs, [d[f"PKCR b={b} {mode}"] for b in bs], st,
                                {"none": "no scrambling", "beta": "translation only (A = I)",
                                 "affine": "random affine (A, β)"}[mode])
            ax.set_xscale("log", base=2)
            ax.set_xticks([1, 2, 4, 8], ["1", "2", "4", "8"])
            ax.set_xlabel("Block size b")
            ax.set_title(f"RM({r},{m}), natural order, joint RPA")
            finish_log(ax)
            ax.set_ylabel("Block error rate")
            ax.legend(loc="lower right")
        fig.suptitle("Effect of Pfister et al. block scrambling on RPA (channel A)",
                     fontsize=10.5, fontweight="bold")
        fig.tight_layout()
        fig.savefig(FIG / "ablation_scrambling.png")
        plt.close(fig)
    # sub-code decoding: BLER vs g
    if any(k[0] == "subcode" for k in by):
        fig, axes = plt.subplots(1, len(codes), figsize=(4.6 * len(codes), 3.8))
        for ax, (r, m) in zip(np.atleast_1d(axes), codes):
            d = by.get(("subcode", r, m), {})
            for i, mode in enumerate(("none", "affine")):
                gs = [g for g in range(4) if f"PKCR b=4 {mode} g={g}" in d]
                if gs:
                    plot_series(ax, gs, [d[f"PKCR b=4 {mode} g={g}"] for g in gs],
                                dict(color=SLOTS[[2, 0][i]], marker="^o"[i]),
                                {"none": "no scrambling", "affine": "random affine scrambling"}[mode])
            ax.set_xticks(range(4), ["0\n(joint)", "1", "2", "3"])
            ax.set_xlabel("g  (decode 2^g sub-codes RM(r, m−g) separately)")
            ax.set_title(f"RM({r},{m}), b = 4")
            finish_log(ax)
            ax.set_ylabel("Block error rate")
            ax.legend(loc="lower right")
        fig.suptitle("Per-interleave decoding as in the theorem vs joint decoding (channel A)",
                     fontsize=10.5, fontweight="bold")
        fig.tight_layout()
        fig.savefig(FIG / "ablation_subcode.png")
        plt.close(fig)
    # interleaver and turbo design: dot plots
    for tag, title, fname in (("interleave", "Interleaver type per receiver", "ablation_interleaver.png"),
                              ("turbo", "Turbo-equalization design (random interleaver)", "ablation_turbo.png")):
        if not any(k[0] == tag for k in by):
            continue
        fig, axes = plt.subplots(1, len(codes), figsize=(5.2 * len(codes), 0.32 * 16 + 1.2))
        for ax, (r, m) in zip(np.atleast_1d(axes), codes):
            d = by.get((tag, r, m), {})
            names = list(d)
            if tag == "interleave":
                fam = {"Memoryless": SLOTS[2], "Genie": SLOTS[5], "Turbo": SLOTS[1], "PKCR": SLOTS[0]}
                cols = [next(c for k, c in fam.items() if n.startswith(k)) for n in names]
            else:
                cols = [SLOTS[1]] * len(names)
            _dot_panel(ax, names, [d[n] for n in names], cols)
            ax.set_title(f"RM({r},{m})")
            ax.set_xlabel("Block error rate (95% interval)")
        fig.suptitle(f"{title} — channel A", fontsize=10.5, fontweight="bold")
        fig.tight_layout()
        fig.savefig(FIG / fname)
        plt.close(fig)


# ======================================================================= E0
def fig_validation(e0, e0b):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0))
    if e0:
        rows = e0["awgn_rm26"]
        x = [r["ebn0_db"] for r in rows]
        for i, (k, lab) in enumerate((("RPA", "RPA"), ("RPA-list8", "RPA + Chase list (8)"),
                                      ("ML", "Exact ML (coset enumeration)"))):
            pts = [{"bler": r[k]["bler"], "bler_lo": r[k]["lo"], "bler_hi": r[k]["hi"],
                    "errors": r[k]["errors"]} for r in rows]
            plot_series(axes[0], x, pts, dict(color=[SLOTS[0], SLOTS[2], INK2][i],
                                              marker="o^s"[i], ls="-" if i < 2 else "--"), lab)
        axes[0].set_xlabel("$E_b/N_0$ (dB)")
        axes[0].set_title("RM(2,6), BPSK over AWGN")
        finish_log(axes[0])
        axes[0].set_ylabel("Block error rate")
        axes[0].legend(loc="lower left")
    if e0b:
        by = defaultdict(list)
        for p in e0b:
            by[(p["r"], p["m"])].append(p)
        for i, (code, lst) in enumerate(sorted(by.items(), key=lambda kv: (kv[0][1], kv[0][0]))):
            lst.sort(key=lambda q: q["p"])
            st = dict(color=SLOTS[i], marker="o^sD"[i])
            k = rm_dimension(code[1], code[0])
            plot_series(axes[1], [q["p"] for q in lst], lst, st,
                        f"RM({code[0]},{code[1]}), R={k / 2**code[1]:.2f}")
            ml = np.array([q["ml_lb"] for q in lst])
            axes[1].plot([q["p"] for q in lst], np.where(ml > 0, ml, np.nan),
                         color=st["color"], ls=":", lw=1.3)
        axes[1].plot([], [], color=INK2, ls=":", lw=1.3,
                     label="ML lower bound\n(same colour; ties count ½)")
        axes[1].set_xlabel("BSC crossover probability p")
        axes[1].set_title("RPA on the BSC (no list)")
        finish_log(axes[1])
        axes[1].legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.suptitle("Validation of the RPA implementation on memoryless channels",
                 fontsize=10.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "validation.png", bbox_inches="tight")
    plt.close(fig)


# ================================================================== tables
def fmt(p):
    if p is None:
        return "–"
    if p["errors"] == 0:
        return f"< {p['bler_hi']:.1e}"
    return f"{p['bler']:.2e}"


def summary(e1, e2, e4, e3=None, e0=None, e0b=None):
    out = ["# Summary tables (auto-generated by scripts/plot_results.py)\n"]
    if e1:
        out.append("## Information rates (bits / channel use)\n")
        out.append("| Channel | ε̄ | C_iid | C_2 | C_4 | C_8 | C_16 | C_sym | C_CSI |")
        out.append("|---|---|---|---|---|---|---|---|---|")
        for name, r in e1["channels"].items():
            cb = r["C_b"]
            out.append(f"| {name} | {r['summary']['eps_bar']:.4f} | {r['C_iid']:.4f} | {cb['2']:.4f} | "
                       f"{cb['4']:.4f} | {cb['8']:.4f} | {cb['16']:.4f} | {r['C_sym']:.4f} ± "
                       f"{r['C_sym_se']:.4f} | {r['C_csi']:.4f} |")
        out.append("")
    if e2:
        for chan in sorted({p["tag"] for p in e2}):
            pts = [p for p in e2 if p["tag"] == chan]
            codes = sorted({(p["r"], p["m"]) for p in pts}, key=lambda c: (c[1], c[0]))
            out.append(f"## BLER, channel {chan}\n")
            out.append("| Receiver | " + " | ".join(f"RM({r},{m}) R={pts[0] and next(q['rate'] for q in pts if q['r']==r and q['m']==m):.3f}" for r, m in codes) + " |")
            out.append("|---|" + "---|" * len(codes))
            for name in ORDER:
                row = [next((q for q in pts if q["scheme"]["name"] == name and (q["r"], q["m"]) == c), None)
                       for c in codes]
                if any(row):
                    out.append(f"| {SERIES[name]['label']} | " + " | ".join(fmt(x) for x in row) + " |")
            out.append("")
            out.append(f"True-channel ML lower bound (fraction of frames where the receiver's wrong "
                       f"output is at least as likely as the transmitted codeword; it bounds ML for "
                       f"that receiver's transmitter, i.e. natural order for the naive/PKCR rows and "
                       f"the shared interleaver for the others), channel {chan}:\n")
            out.append("| Receiver | " + " | ".join(f"RM({r},{m})" for r, m in codes) + " |")
            out.append("|---|" + "---|" * len(codes))
            for name in ORDER[:-1]:
                row = [next((q for q in pts if q["scheme"]["name"] == name and (q["r"], q["m"]) == c), None)
                       for c in codes]
                if any(row):
                    out.append(f"| {SERIES[name]['label']} | " + " | ".join(
                        "–" if x is None else f"{x['ml_lb']:.1e}" for x in row) + " |")
            out.append("")
            out.append(f"Decoding time per frame (single core, ms), channel {chan}:\n")
            out.append("| Receiver | " + " | ".join(f"RM({r},{m})" for r, m in codes) + " |")
            out.append("|---|" + "---|" * len(codes))
            for name in ORDER[:-1]:
                row = [next((q for q in pts if q["scheme"]["name"] == name and (q["r"], q["m"]) == c), None)
                       for c in codes]
                if any(row):
                    out.append(f"| {SERIES[name]['label']} | " + " | ".join(
                        "–" if x is None else f"{x['cpu_ms_per_frame']:.2f}" for x in row) + " |")
            out.append("")
    if e4:
        out.append("## Ablations (channel A)\n")
        by = defaultdict(dict)
        for p in e4:
            by[(p["tag"], p["scheme"]["name"])][(p["r"], p["m"])] = p
        codes = sorted({(p["r"], p["m"]) for p in e4})
        for tag in ("scramble", "subcode", "interleave", "turbo"):
            names = [n for (t, n) in by if t == tag]
            if not names:
                continue
            out.append(f"### {tag}\n")
            out.append("| Variant | " + " | ".join(f"RM({r},{m})" for r, m in codes) + " |")
            out.append("|---|" + "---|" * len(codes))
            for n in names:
                d = by[(tag, n)]
                out.append(f"| {n} | " + " | ".join(fmt(d.get(c)) for c in codes) + " |")
            out.append("")
    if e3:
        out.append("## BLER vs severity (channel-A family, mean burst 10)\n")
        codes = sorted({(p["r"], p["m"]) for p in e3}, key=lambda c: (c[1], c[0]))
        pbs = sorted({p["pi_b"] for p in e3})
        for r, m in codes:
            out.append(f"### RM({r},{m})\n")
            out.append("| Receiver | " + " | ".join(f"Pr(Bad)={pb:.2f}" for pb in pbs) + " |")
            out.append("|---|" + "---|" * len(pbs))
            for name in ORDER:
                row = [next((q for q in e3 if q["scheme"]["name"] == name and (q["r"], q["m"]) == (r, m)
                             and q["pi_b"] == pb), None) for pb in pbs]
                if any(row):
                    out.append(f"| {SERIES[name]['label']} | " + " | ".join(fmt(x) for x in row) + " |")
            out.append("")
    if e0:
        out.append("## Validation: RM(2,6) on BPSK/AWGN\n")
        out.append("| Eb/N0 (dB) | frames | RPA | RPA + Chase list (8) | exact ML |")
        out.append("|---|---|---|---|---|")
        for row in e0["awgn_rm26"]:
            out.append(f"| {row['ebn0_db']:.1f} | {row['frames']} | " + " | ".join(
                f"{row[k]['bler']:.2e} ({row[k]['errors']})" for k in ("RPA", "RPA-list8", "ML")) + " |")
        out.append("")
    if e0b:
        out.append("## Validation: RPA on the BSC\n")
        out.append("ML lower bound counts each likelihood tie as ½ (see docs/method.md).\n")
        out.append("| Code | p | frames | errors | BLER | ML lower bound | ≥ events (ties) |")
        out.append("|---|---|---|---|---|---|---|")
        for p in sorted(e0b, key=lambda q: (q["m"], q["r"], q["p"])):
            out.append(f"| RM({p['r']},{p['m']}) | {p['p']:.3f} | {p['frames']} | {p['errors']} | "
                       f"{fmt(p)} | {p['ml_lb']:.1e} | {p['ml_lb_errors']} ({p.get('ml_lb_ties', '–')}) |")
        out.append("")
    (RES / "summary.md").write_text("\n".join(out))


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    e1, e2, e3, e4 = load("e1_rates"), load("e2_bler_vs_rate"), load("e3_severity"), load("e4_ablations")
    e0, e0b = load("e0_validation"), load("e0_bsc")
    if e1:
        fig_rates(e1)
    if e2:
        for chan in ("A", "B"):
            fig_bler_vs_rate(e2, e1, chan)
    if e3:
        fig_severity(e3)
    if e4:
        fig_ablations(e4)
    if e0 or e0b:
        fig_validation(e0, e0b)
    summary(e1, e2, e4, e3, e0, e0b)
    print("figures:", sorted(p.name for p in FIG.glob("*.png")))
