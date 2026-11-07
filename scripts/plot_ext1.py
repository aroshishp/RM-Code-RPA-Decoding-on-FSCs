"""Figures and summary tables for extension 1 (results/x*.json -> results/figures/ext1_*.png).

Re-runnable at any time; figures whose data are missing are skipped.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_results import (AXIS, FIG, GRID, INK, INK2, MUTED, RES, SLOTS, SURFACE,  # noqa: E402,F401
                          collect_handles, data_floor, finish_log, legend_below, load,
                          plot_series, plt, ref_line)

from rmfsc.analysis import error_count_pmf, fw_curve, predict_bler  # noqa: E402
from rmfsc.montecarlo import channel_from_spec  # noqa: E402
from rmfsc.rm import rm_dimension  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from ext1_common import CH_F8, EXT_CHANNELS, HALF_RATE, NAMES, fsmc  # noqa: E402

SERIES = {
    NAMES["pkcr"]: dict(color=SLOTS[0], marker="o", label=NAMES["pkcr"]),
    "PKCR blocks (b=4), no scrambling + RPA": dict(color=SLOTS[7], marker="h",
                                                   label="PKCR blocks (b=4), no scrambling + RPA"),
    NAMES["turbo"]: dict(color=SLOTS[1], marker="s", label="Turbo-EQ (BCJR ⇄ RPA list) + interleaver"),
    NAMES["int"]: dict(color=SLOTS[2], marker="^", label=NAMES["int"]),
    NAMES["bcjr"]: dict(color=SLOTS[3], marker="v", label="Interleaver + one-shot BCJR + RPA"),
    NAMES["naive"]: dict(color=SLOTS[4], marker="D", label=NAMES["naive"]),
    NAMES["genie"]: dict(color=SLOTS[5], marker="P", label=NAMES["genie"]),
    NAMES["genie_x"]: dict(color=SLOTS[6], marker="*", ms=10.5,
                           label="Genie: other inputs known (matched-filter bound)"),
    NAMES["ref"]: dict(color=INK2, marker="X", ls=":", label="RPA on memoryless W̄ (same marginals, reference)"),
}
ORDER = list(SERIES)
CH_TITLE = {
    "A": "Gilbert–Elliott A (2 states): Pr(Bad) 0.1, burst 10, ε_G 0.005, ε_B 0.5",
    "F8": "Rayleigh FSMC F8 (8 states): 6.3 dB, f_D·T = 0.01, ε̄ = 0.05",
    "EPR4": "EPR4 partial response (8 states, ISI): Es/N0 = 2 dB, 16-level output",
}


def rate_lines(ax, x1, cname):
    r = x1.get(cname) if x1 else None
    if not r:
        return
    ref_line(ax, r["C_iid"], "$C_{\\rm iid}$")
    if "C_csi" not in r:
        ref_line(ax, r["C_bcjr"], "$C_{\\rm BCJR}$", ls="-.")
    ref_line(ax, r["C_sym"], "$C_{\\rm sym}$")
    if "C_csi" in r:
        ref_line(ax, r["C_csi"], "$C_{\\rm CSI}$", ls=":")
    else:
        ref_line(ax, r["C_genie"], "$C_{\\rm genie}$", ls=":")


# ------------------------------------------------------------------ X1 rates
def fig_rates(x1):
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.3))
    # (a) fading family at fixed Doppler
    Ks = [2, 3, 4, 6, 8, 12, 16]
    fam = [x1[f"F{K}"] for K in Ks]
    lines = [("C_csi", "State known  $C_{\\rm CSI}$", SLOTS[5], "P"),
             ("C_sym", "Symmetric capacity  $C_{\\rm sym}$", SLOTS[1], "s"),
             (16, "Block channel  $C_{16}$", SLOTS[0], "o"),
             (4, "Block channel  $C_{4}$", SLOTS[2], "^"),
             ("C_iid", "Bitwise memoryless  $C_{\\rm iid}$", SLOTS[4], "D")]
    ax = axes[0]
    for key, lab, col, mk in lines:
        ys = [f["C_b"][str(key)] if isinstance(key, int) else f[key] for f in fam]
        ax.plot(Ks, ys, color=col, marker=mk, mec=SURFACE, label=lab)
    ax.set_xscale("log", base=2)
    ax.set_xticks(Ks, [str(k) for k in Ks])
    ax.set_xlabel("Number of states K")
    ax.set_ylabel("Rate (bits / channel use)")
    ax.set_title("Rayleigh FSMC family (6.3 dB, f_D·T = 0.01)", fontsize=10)
    ax.annotate("$C_{\\rm BCJR} = C_{\\rm iid}$ for every K (uniform-prior LLRs collapse)",
                (Ks[-1], fam[-1]["C_iid"]), xytext=(0, 7), textcoords="offset points",
                ha="right", fontsize=7.5, color=INK2)
    # (b) partial-response family (same colour per rate as in (a))
    ax = axes[1]
    names = ["dicode", "PR4", "EPR4", "E2PR4"]
    K = [x1[t]["K"] for t in names]
    lines = [("C_genie", "Other inputs known  $C_{\\rm genie}$ (ISI)", SLOTS[6], "*"),
             ("C_sym", "Symmetric capacity  $C_{\\rm sym}$", SLOTS[1], "s"),
             ("C_bcjr", "One-shot BCJR, bitwise  $C_{\\rm BCJR}$ (ISI)", SLOTS[3], "v"),
             (16, "Block channel  $C_{16}$", SLOTS[0], "o"),
             (4, "Block channel  $C_{4}$", SLOTS[2], "^"),
             ("C_iid", "Bitwise memoryless  $C_{\\rm iid}$", SLOTS[4], "D")]
    for key, lab, col, mk in lines:
        ys = [x1[t]["C_b"][str(key)] if isinstance(key, int) else x1[t][key] for t in names]
        ax.plot(K, ys, color=col, marker=mk, mec=SURFACE, label=lab)
    ax.set_xscale("log", base=2)
    ax.set_xticks(K, [f"{t}\nK={k}" for t, k in zip(names, K)])
    ax.set_ylim(0, 1)
    ax.set_title("Partial-response ISI family (2 dB)", fontsize=10)
    fig.suptitle("Information rates as the state space grows", fontsize=10.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    legend_below(fig, collect_handles_ext(axes), ncol=3)
    fig.savefig(FIG / "ext1_rates.png", bbox_inches="tight")
    plt.close(fig)

    # share of the memory gain recovered by the block channel (colour = channel)
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    show = [("A", SLOTS[0], "o"), ("B", SLOTS[7], "h"), ("F2", SLOTS[2], "^"), ("F8", SLOTS[3], "v"),
            ("F16", SLOTS[4], "D"), ("dicode", SLOTS[5], "P"), ("EPR4", SLOTS[6], "*"),
            ("E2PR4", SLOTS[1], "s")]
    bs = sorted(int(b) for b in x1["A"]["C_b"])
    for name, col, mk in show:
        r = x1[name]
        frac = [(r["C_b"][str(b)] - r["C_iid"]) / (r["C_sym"] - r["C_iid"]) for b in bs]
        ax.plot(bs, frac, color=col, marker=mk, mec=SURFACE, label=f"{name} (K={r['K']})")
    ax.set_xscale("log", base=2)
    ax.set_xticks(bs, [str(b) for b in bs])
    ax.set_ylim(-0.02, 1.0)
    ax.set_xlabel("Block size b")
    ax.set_ylabel("$(C_b - C_{\\rm iid}) / (C_{\\rm sym} - C_{\\rm iid})$")
    ax.set_title("Share of the memory gain kept by the b-bit block channel", fontsize=10)
    ax.legend(loc="upper left", fontsize=7.6, ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / "ext1_block_memory.png")
    plt.close(fig)


def fig_pkcr_depth(x1):
    fig, ax = plt.subplots(figsize=(6.6, 4.3))
    show = [("A", SLOTS[0], "o"), ("B", SLOTS[7], "h"), ("F2", SLOTS[2], "^"), ("F8", SLOTS[3], "v"),
            ("F16", SLOTS[4], "D"), ("EPR4", SLOTS[6], "*")]
    ms = sorted(int(m) for m in x1["A"]["pkcr_depth"]["4"])
    ns = [2**m for m in ms]
    ax.plot(ns, ns, color=AXIS, lw=1.0, ls="--", zorder=0)
    for name, col, mk in show:
        g = [x1[name]["pkcr_depth"]["4"][str(m)] for m in ms]
        sub = [2 ** (m - gg) if gg is not None else np.nan for m, gg in zip(ms, g)]
        ax.plot(ns, sub, color=col, marker=mk, mec=SURFACE, label=f"{name} (K={x1[name]['K']})")
    ax.axhline(256, color=INK2, lw=0.8, ls=":")
    ax.axvspan(2**6, 2**11, color=GRID, alpha=0.5, lw=0)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=2)
    ax.text(2**12.6, 2**12.6 * 2.3, "no interleaving (g = 0)", color=MUTED, fontsize=7.5, rotation=45,
            rotation_mode="anchor", transform_rotates_text=True, ha="left", va="bottom")
    ax.text(2**11.15, 256 * 1.12, "sub-code length 256", color=INK2, fontsize=7.5, ha="left")
    ax.text(2**6.15, 2**19.6, "lengths\nsimulated", color=MUTED, fontsize=7.5, va="top")
    ax.set_xlabel("Code length n = 2^m")
    ax.set_ylabel("Length of each sub-code RM(r, m − g)")
    ax.set_title("Sub-codes left for the theorem's decoder (b = 4)\n"
                 "smallest depth g with one interleave within TV 0.01 of memoryless", fontsize=10)
    ax.legend(loc="lower right", fontsize=7.8)
    fig.tight_layout()
    fig.savefig(FIG / "ext1_pkcr_depth.png")
    plt.close(fig)


# ------------------------------------------------------------- X2 BLER sweeps
def fig_bler_vs_rate(x2, x1, cname):
    pts = [p for p in x2 if p["tag"] == cname and p["m"] >= 7 and p["m"] <= 10]
    if not pts:
        return
    by = defaultdict(list)
    for p in pts:
        by[(p["scheme"]["name"], p["m"])].append(p)
    ms = sorted({p["m"] for p in pts})
    fig, axes = plt.subplots(1, len(ms), figsize=(3.7 * len(ms), 4.3), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, m in zip(axes, ms):
        for name in ORDER:
            lst = sorted(by.get((name, m), []), key=lambda q: q["rate"])
            if lst:
                plot_series(ax, [q["rate"] for q in lst], lst, SERIES[name], SERIES[name]["label"])
        rate_lines(ax, x1, cname)
        ax.set_title(f"n = {2**m}")
        ax.set_xlabel("Code rate R = k/n")
        ax.set_xlim(0, 1)
    floor = data_floor(axes)
    for ax, m in zip(axes, ms):
        finish_log(ax, floor)
        codes = sorted({(q["r"], q["rate"]) for q in pts if q["m"] == m})
        for r, R in codes:
            ax.annotate(f"RM({r},{m})", (R, 1.12), fontsize=7, color=MUTED, ha="center",
                        annotation_clip=False)
    axes[0].set_ylabel("Block error rate")
    fig.suptitle(f"BLER vs rate — {CH_TITLE[cname]}", fontsize=10.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    legend_below(fig, collect_handles_ext(axes), ncol=3)
    fig.savefig(FIG / f"ext1_bler_vs_rate_{cname}.png", bbox_inches="tight")
    plt.close(fig)


def collect_handles_ext(axes):
    seen = {}
    for ax in np.atleast_1d(axes).ravel():
        for h, lab in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(lab, h)
    order = [SERIES[k]["label"] for k in ORDER if SERIES[k]["label"] in seen]
    order += [k for k in seen if k not in order]
    return [seen[k] for k in order], order


# ---------------------------------------------------------- X4 count model
def fw_raw(x4, r, m, key="fw"):
    d = (x4 or {}).get(key, {}).get(f"{r},{m}")
    if not d:
        return None
    return np.array(d["w"], float), np.array(d["errors"], float), np.array(d["frames"], float)


def fw_table(x4, r, m):
    """(w = 0..n, f(w)) from the X4 grid via analysis.fw_curve, plus the smallest weight
    with an observed failure (below it f is extrapolated)."""
    raw = fw_raw(x4, r, m)
    if raw is None:
        return None
    w, e, F = raw
    n = 1 << m
    return np.arange(n + 1), fw_curve(w, e, F, n), float(w[e > 0].min())


def w_at(x4, r, m, level=0.5):
    """Weight at which f(w) crosses ``level`` (logit interpolation)."""
    w, f, _ = fw_table(x4, r, m)
    fc = np.clip(f, 1e-12, 1 - 1e-12)
    lg = np.log(fc / (1 - fc))
    k = np.searchsorted(lg, np.log(level / (1 - level)))
    k = int(np.clip(k, 1, len(w) - 1))
    return float(np.interp(np.log(level / (1 - level)), lg[k - 1:k + 1], w[k - 1:k + 1]))


_PMF: dict = {}


def count_pmf(chan_spec, n):
    key = (json.dumps(chan_spec, sort_keys=True), n)
    if key not in _PMF:
        _PMF[key] = error_count_pmf(channel_from_spec(chan_spec), n)
    return _PMF[key]


def model(x4, pmf, r, m):
    """(count-model BLER, share of it from w below the smallest weight with an observed
    failure, where f is extrapolated), or None if f(w) is unknown."""
    tab = fw_table(x4, r, m)
    if tab is None:
        return None
    w, f, w1 = tab
    total = predict_bler(pmf, w, f)
    low = predict_bler(np.where(np.arange(len(pmf)) < w1, pmf, 0.0), w, f)
    return total, (low / total if total > 0 else 0.0)


def predicted(x4, chan_spec, r, m):
    """Count model for interleaved RPA on chan_spec: (BLER, extrapolated share) or None."""
    return model(x4, count_pmf(chan_spec, 1 << m), r, m)


def predicted_bsc(x4, eps, r, m):
    from scipy.stats import binom
    n = 1 << m
    return model(x4, binom.pmf(np.arange(n + 1), n, eps), r, m)


def fig_length(x2, x4):
    pts = [p for p in x2 if (p["r"], p["m"]) in HALF_RATE]
    if not pts:
        return
    chans = [c for c in EXT_CHANNELS if any(p["tag"] == c for p in pts)]
    fig, axes = plt.subplots(1, len(chans), figsize=(4.6 * len(chans), 4.3), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, cname in zip(axes, chans):
        by = defaultdict(list)
        for p in pts:
            if p["tag"] == cname:
                by[p["scheme"]["name"]].append(p)
        for name in ORDER:
            lst = sorted(by.get(name, []), key=lambda q: q["n"])
            if lst:
                plot_series(ax, [q["n"] for q in lst], lst, SERIES[name], SERIES[name]["label"],
                            bridge=False)
        spec = EXT_CHANNELS[cname]
        if spec["type"] != "isi" and x4:
            eb = channel_from_spec(spec).summary()["eps_bar"]
            ns, pi, pr = [], [], []
            for (r, m) in HALF_RATE:
                a, b = predicted(x4, spec, r, m), predicted_bsc(x4, eb, r, m)
                if a is not None:
                    ns.append(2**m)
                    pi.append(a[0])
                    pr.append(b[0])
            if ns:
                ax.plot(ns, pi, color=SERIES[NAMES["int"]]["color"], lw=1.0, ls="--", zorder=1)
                ax.plot(ns, pr, color=INK2, lw=1.0, ls="--", zorder=1)
                ax.plot([], [], color=INK, lw=1.0, ls="--", label="error-count model (same colour)")
        # at n = 2048 every receiver, memoryless reference included, is decoder-limited
        ax.axvspan(2**10.6, 2**11.5, color=GRID, alpha=0.55, lw=0, zorder=0)
        ax.text(2**11, 0.03, "decoder-limited\n(ML bound 0)", transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=7.2, color=INK2)
        ax.set_xscale("log", base=2)
        ax.set_xlim(2**4.6, 2**11.5)
        ax.set_xticks([32, 128, 512, 2048], ["32\nRM(2,5)", "128\nRM(3,7)", "512\nRM(4,9)", "2048\nRM(5,11)"])
        ax.set_xlabel("Code length n (rate-1/2 codes)")
        ax.set_title(CH_TITLE[cname].split(":")[0], fontsize=10)
    floor = data_floor(axes)
    for ax in axes:
        finish_log(ax, floor)
    axes[0].set_ylabel("Block error rate")
    fig.suptitle("Does the trick keep working as the code gets longer?  Rate-1/2 RM codes",
                 fontsize=10.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0.2, 1, 1))
    legend_below(fig, collect_handles_ext(axes), ncol=3)
    fig.savefig(FIG / "ext1_length_scaling.png", bbox_inches="tight")
    plt.close(fig)


# -------------------------------------------------------------- X3 families
FAM_FIXED = ["F2", "F3", "F4", "F6", "F8", "F12", "F16"]


def fig_fading_family(x3, x1, x4):
    pts = [p for p in x3 if p["tag"] == "fading"]
    if not pts:
        return
    codes = sorted({(p["r"], p["m"]) for p in pts}, key=lambda c: (c[1], c[0]))
    fig, axes = plt.subplots(1, len(codes) + 1, figsize=(4.5 * (len(codes) + 1), 4.3))
    for ax, (r, m) in zip(axes, codes):
        for name in ORDER:
            lst = [p for p in pts if p["scheme"]["name"] == name and (p["r"], p["m"]) == (r, m)
                   and p["chan_name"] in FAM_FIXED]
            lst.sort(key=lambda q: q["channel"]["K"])
            if lst:
                plot_series(ax, [q["channel"]["K"] for q in lst], lst, SERIES[name], SERIES[name]["label"])
        ref = [p for p in pts if p["rx"] == "ref" and (p["r"], p["m"]) == (r, m)]
        if ref:
            ax.axhline(ref[0]["bler"] if ref[0]["errors"] else ref[0]["bler_hi"], color=INK2, ls=":", lw=1.2)
            ax.plot([], [], color=INK2, ls=":", marker="X", label=SERIES[NAMES["ref"]]["label"])
        ax.set_xscale("log", base=2)
        ax.set_xticks([2, 4, 8, 16], ["2", "4", "8", "16"])
        ax.set_xlabel("Number of states K (f_D·T = 0.01)")
        k = rm_dimension(m, r)
        ax.set_title(f"RM({r},{m}), R = {k / 2**m:.2f}", fontsize=10)
    # last panel: interleaved RPA against the dispersion index, all 11 channels
    # (one receiver, so one colour; marker = Doppler group; codes labelled directly)
    ax = axes[-1]
    col = SERIES[NAMES["int"]]["color"]
    for i, (r, m) in enumerate(codes):
        lst = [p for p in pts if p["rx"] == "int" and (p["r"], p["m"]) == (r, m)]
        D = np.array([x1[p["chan_name"]]["D"] for p in lst])
        fixed = np.array([p["chan_name"] in FAM_FIXED for p in lst])
        y = np.array([p["bler"] if p["errors"] else p["bler_hi"] for p in lst])
        lo = np.array([p["bler_lo"] for p in lst])
        hi = np.array([p["bler_hi"] for p in lst])
        ax.vlines(D, lo, hi, color=col, lw=0.8, alpha=0.6)
        ax.plot(D[fixed], y[fixed], ls="none", marker="^", color=col, mec=SURFACE,
                label="f_D·T = 0.01 (K = 2 … 16)" if i == 0 else None)
        ax.plot(D[~fixed], y[~fixed], ls="none", marker="D", ms=5.5, color=col, mec=INK, mew=0.8,
                label="f_D·T = 0.005 or 0.02 (controls)" if i == 0 else None)
        if x4:
            Dg, pg = [], []
            for name in FAM_FIXED + ["F2@0.005", "F4@0.005", "F8@0.02", "F16@0.02"]:
                v = predicted(x4, x1[name]["spec"], r, m)
                if v is not None:
                    Dg.append(x1[name]["D"])
                    pg.append(v[0])
            if Dg:
                o = np.argsort(Dg)
                ax.plot(np.array(Dg)[o], np.array(pg)[o], color=col, lw=1.0, ls="--", zorder=1)
        k = rm_dimension(m, r)
        above = i == len(codes) - 1                     # top curve: label above, else below
        ax.annotate(f"RM({r},{m}), R = {k / 2**m:.2f}", (D.max(), y[np.argmax(D)]),
                    xytext=(0, 11 if above else -11), textcoords="offset points", fontsize=7.8,
                    color=INK2, ha="right", va="bottom" if above else "top")
    ax.plot([], [], color=col, lw=1.0, ls="--", label="error-count model")
    ax.set_xscale("log")
    ax.set_xlim(2.6, 40)
    ax.set_xticks([3, 5, 10, 20, 30], ["3", "5", "10", "20", "30"])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xlabel("Dispersion index D of the error count")
    ax.set_title("Random interleaver + RPA: all 11 FSMCs", fontsize=10)
    ax.legend(loc="lower right", fontsize=7.5)
    floor = data_floor(axes)
    for ax in axes:
        finish_log(ax, floor)
    axes[0].set_ylabel("Block error rate")
    fig.suptitle("Growing the state space of a fading channel (Rayleigh FSMC, ε̄ = 0.05)",
                 fontsize=10.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    legend_below(fig, collect_handles_ext(axes[:-1]), ncol=3)
    fig.savefig(FIG / "ext1_state_space_fading.png", bbox_inches="tight")
    plt.close(fig)


def fig_isi_family(x3, x1):
    pts = [p for p in x3 if p["tag"] == "isi"]
    if not pts:
        return
    names = ["dicode", "PR4", "EPR4", "E2PR4"]
    codes = sorted({(p["r"], p["m"]) for p in pts}, key=lambda c: (c[1], c[0]))
    fig, axes = plt.subplots(1, len(codes), figsize=(4.8 * len(codes), 4.3), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (r, m) in zip(axes, codes):
        for name in ORDER:
            lst = [p for p in pts if p["scheme"]["name"] == name and (p["r"], p["m"]) == (r, m)]
            lst.sort(key=lambda q: names.index(q["chan_name"]))
            if lst:
                plot_series(ax, [x1[q["chan_name"]]["K"] for q in lst], lst, SERIES[name],
                            SERIES[name]["label"])
        ax.set_xscale("log", base=2)
        ax.set_xticks([2, 4, 8, 16], [f"{t}\nK={x1[t]['K']}" for t in names])
        k = rm_dimension(m, r)
        ax.set_title(f"RM({r},{m}), R = {k / 2**m:.2f}", fontsize=10)
    floor = data_floor(axes)
    for ax in axes:
        finish_log(ax, floor)
    axes[0].set_ylabel("Block error rate")
    fig.suptitle("Growing the state space of an ISI channel (partial response, 2 dB)",
                 fontsize=10.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    legend_below(fig, collect_handles_ext(axes), ncol=3)
    fig.savefig(FIG / "ext1_state_space_isi.png", bbox_inches="tight")
    plt.close(fig)


def fig_countmodel(x4, x2, x3, x1):
    if not x4 or not x4.get("fw"):
        return
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.6))
    # (a) f(w) of the rate-1/2 family; colour = length (sequential ink ramp)
    ax = axes[0]
    ramp = ["#a9a79d", "#7d7b74", "#4a4946", "#0b0b0b"]
    # label anchor per length: (f level on the curve, offset in points, alignment)
    where = {32: (0.55, (9, -16), "left"), 128: (0.001, (-7, 0), "right"),
             512: (0.003, (7, 0), "left"), 2048: (0.3, (-7, 0), "right")}
    for (r, m), col in zip(HALF_RATE, ramp):
        raw = fw_raw(x4, r, m)
        if raw is None:
            continue
        w, e, F = raw
        n = 1 << m
        hit = e > 0
        ax.plot(w[hit] / n, e[hit] / F[hit], color=col, marker="o", ms=4.5, mec=SURFACE)
        edge = np.nonzero(~hit & (w < w[hit].min()))[0]       # last weight with no failure
        if edge.size:
            j = edge[-1]
            ax.plot(w[j] / n, 1 - 0.025 ** (1 / F[j]), ls="none", marker="o", ms=4.5,
                    mfc="none", mec=col, mew=1.0)
        lev, off, ha = where[n]
        ax.annotate(f"n = {n}\nw₅₀/n = {w_at(x4, r, m) / n:.3f}", (w_at(x4, r, m, lev) / n, lev),
                    xytext=off, textcoords="offset points", ha=ha, va="center", fontsize=7.4,
                    color=col)
    ax.axvline(0.05, color=INK2, lw=0.9, ls=":", zorder=0)
    ax.text(0.05, 0.03, " ε̄ = 0.05", transform=ax.get_xaxis_transform(), fontsize=7.5, color=INK2)
    ax.plot([], [], ls="none", marker="o", mfc="none", mec=INK2,
            label="largest w with 0 failures (95% upper bound)")
    ax.set_yscale("log")
    ax.set_ylim(1e-5, 1.3)
    ax.set_xlim(0, 0.21)
    ax.set_xlabel("Fraction of positions in error, w / n")
    ax.set_ylabel("Decoder failure probability f(w)")
    ax.set_title("(a) Decoder failure on random weight-w errors\nrate-1/2 codes, decoder policy of §4",
                 fontsize=10)
    ax.legend(fontsize=7.4, loc="lower right")
    # (b) what the channel contributes: the error-count law at n = 512
    ax = axes[1]
    from scipy.stats import binom
    n, (r, m) = 512, (4, 9)
    show = [("BSC(0.05)", None, INK2, ":"), ("F2", fsmc(2), SLOTS[2], "-"),
            ("F8", fsmc(8), SLOTS[3], "-"), ("F16", fsmc(16), SLOTS[4], "-")]
    ww = np.arange(n + 1)
    if fw_raw(x4, r, m) is not None:
        w10, w90 = w_at(x4, r, m, 0.1), w_at(x4, r, m, 0.9)
        ax.axvspan(w10, w90, color=GRID, alpha=0.9, lw=0, zorder=0)
        ax.text((w10 + w90) / 2, 0.97, f"RM({r},{m}) fails here\n(f from 0.1 to 0.9)",
                transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=7.4, color=INK2)
    for lab, spec, col, ls in show:
        pmf = binom.pmf(ww, n, 0.05) if spec is None else count_pmf(spec, n)
        D = 1.0 if spec is None else x1[lab]["D"]
        v = model(x4, pmf, r, m)
        txt = f"{lab}: D = {D:.1f}" + ("" if v is None else f", model BLER {v[0]:.1e}")
        ax.plot(ww, pmf, color=col, ls=ls, lw=1.6, label=txt)
    ax.set_xlim(0, 120)
    ax.set_ylim(0, None)
    ax.set_xlabel(f"Number of channel errors W in a frame (n = {n})")
    ax.set_ylabel("Pr(W = w)")
    ax.set_title("(b) Error-count law at ε̄ = 0.05\nBLER ≈ probability mass right of the band",
                 fontsize=10)
    ax.legend(fontsize=7.2, loc="center right")
    # (c) predicted vs measured; colour = channel, marker = receiver
    ax = axes[2]
    pairs = []
    for p in x2 or []:
        if p["rx"] in ("int", "ref") and p["tag"] in ("A", "F8"):
            spec = EXT_CHANNELS[p["tag"]]
            if p["rx"] == "int":
                v = predicted(x4, spec, p["r"], p["m"])
            else:
                v = predicted_bsc(x4, channel_from_spec(spec).summary()["eps_bar"], p["r"], p["m"])
            if v is not None:
                pairs.append((p, v[0], p["tag"], p["rx"]))
    for p in x3 or []:
        if p["tag"] == "fading" and p["rx"] == "int":
            v = predicted(x4, p["channel"], p["r"], p["m"])
            if v is not None:
                pairs.append((p, v[0], "X3", "int"))
    styles = {("A", "int"): (SLOTS[0], "o", "Gilbert–Elliott A: interleaver + RPA"),
              ("A", "ref"): (SLOTS[0], "X", "Gilbert–Elliott A: memoryless reference"),
              ("F8", "int"): (SLOTS[3], "o", "FSMC F8: interleaver + RPA"),
              ("F8", "ref"): (SLOTS[3], "X", "FSMC F8: memoryless reference"),
              ("X3", "int"): (MUTED, "o", "11 FSMCs of X3: interleaver + RPA")}
    handles = {}
    for p, v, grp, rx in sorted(pairs, key=lambda t: t[2] != "X3"):   # family in the background
        if p["errors"] == 0:
            continue
        col, mk, lab = styles[(grp, rx)]
        h = ax.errorbar(v, p["bler"], yerr=[[p["bler"] - p["bler_lo"]], [p["bler_hi"] - p["bler"]]],
                        color=col, marker=mk, ms=6 if mk == "o" else 7, mec=SURFACE, ls="none", lw=0.8)
        handles.setdefault(lab, h)
    lim = [1e-6, 1.5]
    ax.plot(lim, lim, color=AXIS, lw=1.0, ls="--", zorder=0)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ax.set_xlabel("Predicted by the error-count model")
    ax.set_ylabel("Measured BLER (Monte Carlo, 95% CI)")
    ax.set_title("(c) Model vs simulation\nevery point with ≥ 1 block error", fontsize=10)
    labs = [s[2] for s in styles.values() if s[2] in handles]
    ax.legend([handles[k] for k in labs], labs, fontsize=7.2, loc="upper left")
    fig.suptitle("Interleaved memoryless decoding on fading channels depends only on the error count",
                 fontsize=10.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "ext1_countmodel.png")
    plt.close(fig)


# ------------------------------------------- idealised decoder: length scaling
IDEAL_NS = [2**k for k in range(5, 14)]
IDEAL_CH = [("BSC(0.05)", None, INK2, ":", "X"), ("F2", fsmc(2), SLOTS[2], "-", "^"),
            ("F8", fsmc(8), SLOTS[3], "-", "v"), ("F16", fsmc(16), SLOTS[4], "-", "D")]
_IDEAL: dict = {}


def p_star(R):
    """BSC crossover at which the capacity equals R, h^-1(1 - R)."""
    from scipy.optimize import brentq
    return brentq(lambda p: -p * np.log2(p) - (1 - p) * np.log2(1 - p) - (1 - R), 1e-12, 0.5)


def ideal_bler(spec, n, R=0.5, eps=0.05):
    """BLER after a random interleaver of a decoder that fails iff W > n h^-1(1 - R)
    (exact count law; spec None = memoryless BSC(eps))."""
    key = ("bsc" if spec is None else json.dumps(spec, sort_keys=True), n, R)
    if key not in _IDEAL:
        from scipy.stats import binom
        w = np.arange(n + 1)
        pmf = binom.pmf(w, n, eps) if spec is None else count_pmf(spec, n)
        _IDEAL[key] = float(pmf[w > p_star(R) * n].sum())
    return _IDEAL[key]


def fig_effective_length(x1):
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.3), sharey=True)
    ns = np.array(IDEAL_NS, float)
    for lab, spec, col, ls, mk in IDEAL_CH:
        D = 1.0 if spec is None else x1[lab]["D"]
        v = np.array([ideal_bler(spec, n) for n in IDEAL_NS])
        ok = v > 1e-13
        txt = "memoryless BSC(0.05)" if spec is None else f"{lab}, K = {lab[1:]}: D = {D:.1f}"
        for ax, x in ((axes[0], ns), (axes[1], ns / D)):
            ax.plot(x[ok], v[ok], color=col, ls=ls, marker=mk, mec=SURFACE, label=txt,
                    zorder=4 if spec is None else 2, lw=2.0 if spec is None else 1.6)
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_ylim(1e-12, 1.5)
    axes[0].set_xticks([32, 128, 512, 2048, 8192], ["32", "128", "512", "2048", "8192"])
    axes[1].set_xticks([1, 4, 16, 64, 256, 1024], ["1", "4", "16", "64", "256", "1024"])
    axes[0].set_xlabel("Code length n")
    axes[1].set_xlabel("Effective length n / D")
    axes[0].set_ylabel("Block error rate")
    axes[0].set_title("(a) against the code length", fontsize=10)
    axes[1].set_title("(b) against n / D: the curves nearly collapse", fontsize=10)
    axes[1].legend(fontsize=7.8, loc="lower left")
    fig.suptitle("Ideal rate-1/2 threshold decoder after a random interleaver "
                 f"(fails iff W > {p_star(0.5):.3f}·n), ε̄ = 0.05", fontsize=10.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "ext1_effective_length.png")
    plt.close(fig)


def fig_pkcr_isi(x3):
    pts = [p for p in x3 if p["tag"] == "pkcr_ablation"]
    if not pts:
        return
    codes = sorted({(p["r"], p["m"]) for p in pts}, key=lambda c: (c[1], c[0]))
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    cols = {"none": SLOTS[7], "affine": SLOTS[0]}
    handles = []
    for i, (r, m) in enumerate(codes):
        for scr in ("none", "affine"):
            lst = sorted([p for p in pts if (p["r"], p["m"]) == (r, m) and p["scheme"]["scramble"] == scr],
                         key=lambda q: q["scheme"]["b"])
            st = dict(color=cols[scr], marker="os"[i], ls=["-", "--"][i])
            lab = f"RM({r},{m}), {'no scrambling' if scr == 'none' else 'affine scrambling'}"
            plot_series(ax, [q["scheme"]["b"] for q in lst], lst, st)
            handles.append(plt.Line2D([], [], color=st["color"], marker=st["marker"], ls=st["ls"],
                                      mec=SURFACE, label=lab))
    ref_line(ax, 3, "EPR4 memory L = 3", ls=":")
    ax.set_xscale("log", base=2)
    ax.set_xticks([2, 4, 8], ["2", "4", "8"])
    ax.set_xlabel("Block size b")
    finish_log(ax)
    ax.set_ylabel("Block error rate")
    ax.set_title("PKCR block front end + RPA on EPR4 (2 dB), natural order", fontsize=10)
    ax.legend(handles=handles, fontsize=7.8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / "ext1_pkcr_ablation_isi.png", bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ summary
def fmt(p):
    if p is None:
        return "–"
    if p["errors"] == 0:
        return f"< {p['bler_hi']:.1e}"
    return f"{p['bler']:.2e}"


def summary(x1, x2, x3, x4):
    out = ["# Extension 1 — summary tables (auto-generated by scripts/plot_ext1.py)\n"]
    if x1:
        out.append("## Channels: rates, memory and PKCR depth\n")
        out.append("| Channel | K | ε̄ | C_iid | C_BCJR | C_4 | C_16 | C_sym | C_CSI / C_genie | D | "
                   "g (n=1024) | g (n=2^16) |")
        out.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for name, r in x1.items():
            eb = r["summary"].get("eps_bar")
            top = r.get("C_csi", r.get("C_genie"))
            out.append(f"| {name} | {r['K']} | {'–' if eb is None else f'{eb:.4f}'} | {r['C_iid']:.3f} | "
                       f"{r['C_bcjr']:.3f} | {r['C_b']['4']:.3f} | {r['C_b']['16']:.3f} | "
                       f"{r['C_sym']:.3f} | {top:.3f} | {r.get('D', float('nan')):.1f} | "
                       f"{r['pkcr_depth']['4']['10']} | {r['pkcr_depth']['4']['16']} |")
        out.append("\ng: smallest PKCR interleaving depth (b = 4) keeping each interleave within "
                   "TV 0.01 of the memoryless block channel; sub-codes then have length 2^(m−g).\n")
    if x2:
        for cname in EXT_CHANNELS:
            pts = [p for p in x2 if p["tag"] == cname]
            if not pts:
                continue
            codes = sorted({(p["r"], p["m"]) for p in pts}, key=lambda c: (c[1], c[0]))
            out.append(f"## BLER, {CH_TITLE[cname]}\n")
            out.append("| Receiver | " + " | ".join(
                f"RM({r},{m}) R={rm_dimension(m, r) / 2**m:.2f}" for r, m in codes) + " |")
            out.append("|---|" + "---|" * len(codes))
            for name in ORDER:
                row = [next((q for q in pts if q["scheme"]["name"] == name and (q["r"], q["m"]) == c), None)
                       for c in codes]
                if any(row):
                    out.append(f"| {SERIES[name]['label']} | " + " | ".join(fmt(x) for x in row) + " |")
            if x4 and EXT_CHANNELS[cname]["type"] != "isi":
                eb = channel_from_spec(EXT_CHANNELS[cname]).summary()["eps_bar"]
                row_i = [predicted(x4, EXT_CHANNELS[cname], r, m) for r, m in codes]
                row_r = [predicted_bsc(x4, eb, r, m) for r, m in codes]

                def f(v):
                    if v is None:
                        return "–"
                    txt = "*< 1e-6*" if v[0] < 1e-6 else f"*{v[0]:.2e}*"
                    return txt + (" †" if v[1] > 0.5 else "")
                out.append("| *Error-count model: interleaver + RPA* | " + " | ".join(map(f, row_i)) + " |")
                out.append("| *Error-count model: memoryless reference* | " + " | ".join(map(f, row_r)) + " |")
                out.append("\n† more than half of the predicted BLER comes from error weights below the "
                           "smallest one at which the decoder was seen to fail (f(w) extrapolated).")
            out.append("")
    if x3:
        for tag, title in (("fading", "Fading family (Rayleigh FSMC, ε̄ = 0.05)"),
                           ("isi", "ISI family (partial response, 2 dB)"),
                           ("pkcr_ablation", "PKCR ablation on EPR4")):
            pts = [p for p in x3 if p["tag"] == tag]
            if not pts:
                continue
            out.append(f"## {title}\n")
            cols = sorted({(p["r"], p["m"], p["scheme"]["name"]) for p in pts},
                          key=lambda c: (c[1], c[0], ORDER.index(c[2]) if c[2] in ORDER else 99, c[2]))
            chans = list(dict.fromkeys(p["chan_name"] for p in pts))
            out.append("| Channel | " + " | ".join(f"RM({r},{m}) {n}" for r, m, n in cols) + " |")
            out.append("|---|" + "---|" * len(cols))
            for c in chans:
                row = [next((q for q in pts if q["chan_name"] == c and (q["r"], q["m"], q["scheme"]["name"]) == k),
                            None) for k in cols]
                out.append(f"| {c} | " + " | ".join(fmt(x) for x in row) + " |")
            out.append("")
    if x4:
        out.append("## Decoder thresholds (X4): f(w) = 0.5 crossing vs the BSC capacity crossover\n")
        out.append("| Code | n | R | decoder | w₅₀/n | h⁻¹(1−R) | ratio |")
        out.append("|---|---|---|---|---|---|---|")
        for k in sorted(x4["fw"], key=lambda k: (int(k.split(",")[1]), int(k.split(",")[0]))):
            r, m = map(int, k.split(","))
            n, R = 1 << m, rm_dimension(m, r) / (1 << m)
            w50, ps = w_at(x4, r, m) / n, p_star(R)
            dec = "RPA" if r <= 3 else "SRPA + 4 automorphisms"
            out.append(f"| RM({r},{m}) | {n} | {R:.2f} | {dec} | {w50:.3f} | {ps:.3f} | {w50 / ps:.2f} |")
        out.append("")
    if x1:
        out.append("## Ideal rate-1/2 threshold decoder after a random interleaver\n")
        out.append(f"Fails iff the frame has more than {p_star(0.5):.3f}·n channel errors; exact error-count "
                   "law; ε̄ = 0.05.\n")
        show = [2**k for k in (7, 9, 11, 13)]
        out.append("| Channel | D | " + " | ".join(f"n = {n}" for n in show) + " |")
        out.append("|---|---|" + "---|" * len(show))
        for lab, spec, *_ in IDEAL_CH:
            D = 1.0 if spec is None else x1[lab]["D"]
            out.append(f"| {lab} | {D:.1f} | " + " | ".join(f"{ideal_bler(spec, n):.1e}" for n in show) + " |")
        out.append("")
    (RES / "ext1_summary.md").write_text("\n".join(out))


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    x1, x2, x3, x4 = load("x1_channels"), load("x2_bler"), load("x3_families"), load("x4_countmodel")
    made = []
    if x1:
        fig_rates(x1)
        fig_pkcr_depth(x1)
        made += ["ext1_rates", "ext1_pkcr_depth"]
    if x2:
        for c in EXT_CHANNELS:
            fig_bler_vs_rate(x2, x1, c)
        fig_length(x2, x4)
        made += ["ext1_bler_vs_rate_*", "ext1_length_scaling"]
    if x3:
        fig_fading_family(x3, x1, x4)
        fig_isi_family(x3, x1)
        fig_pkcr_isi(x3)
        made += ["ext1_state_space_*", "ext1_pkcr_ablation_isi"]
    if x4:
        fig_countmodel(x4, x2, x3, x1)
        made.append("ext1_countmodel")
    if x1:
        fig_effective_length(x1)
        made.append("ext1_effective_length")
    summary(x1, x2, x3, x4)
    print("figures:", made)
