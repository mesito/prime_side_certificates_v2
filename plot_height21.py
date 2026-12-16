"""plot_height21.py -- Figure 2 of Section 16 (plain matplotlib).

(a) the cutoff exponent alpha needed for a whole range against the normalised depth y = h log(T/2pi):
    blocks of 9000 zeros of E2 and E3 (median, range over the blocks), the window at 1.44e20 (blocks of
    9000 zeros and the whole window of 10^4 zeros), and the law alpha = 1/2 + 1.6/y;
(b) C_{L,H}(t) computed from the prime powers below sqrt(T/2pi) at 1.44e20 (alpha = 1/2) on a stretch of
    the window, H = 0.5 and 0.1, the threshold 2 and the ordinates of the zeros of the stretch.
Reads results/height21_summary.json, results/height21_zero_side.json, results/height21_closure_a0.500_C.npz
and the window (height21.load_window); writes results/fig_height21.pdf.
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import height21 as h21          # noqa: E402
from height21 import psc15      # noqa: E402

T0, WIDTH = 700.0, 12.0         # stretch of panel (b): t - (first zero) in [T0, T0 + WIDTH]


def main(out=os.path.join(psc15.RESULTS, "fig_height21.pdf")):
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
                         "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False, "pdf.fonttype": 42,
                         "savefig.bbox": "tight", "savefig.dpi": 400})
    su = psc15.load_json("height21_summary.json")
    zs = psc15.load_json("height21_zero_side.json")
    cz = np.load(os.path.join(psc15.RESULTS, "height21_closure_a0.500_C.npz"))
    off, calL, w = h21.load_window()

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1, 1.25], "wspace": 0.32})
    # ---------------------------------------------------------------- (a)
    styles = {"E2": ("#7a8fa6", "o", -0.025, "E2, $8.4\\times10^9$ (85 blocks)"),
              "E3": ("#2f5d8a", "s", 0.0, "E3, $3.06\\times10^{10}$ (221 blocks)"),
              "Z21": ("#c0392b", "D", 0.025, "$1.44\\times10^{20}$ (blocks of 9000)")}
    for nm, (col, mk, dx, lab) in styles.items():
        rows = su[nm]["rows"]
        y = np.array([r["y"] for r in rows]) * (1 + dx)
        med = np.array([r["alpha_median"] for r in rows])
        lo = np.array([r["alpha_min"] for r in rows])
        hi = np.array([r["alpha_max"] for r in rows])
        ax.errorbar(y, med, yerr=[med - lo, hi - med], fmt=mk, ms=3.6, color=col, ecolor=col, elinewidth=0.9,
                    capsize=1.8, lw=0, label=lab, zorder=3)
    need = sorted(zs["alpha_needed"], key=lambda r: r["y"])
    ax.plot([r["y"] for r in need], [r["alpha_whole"] for r in need], "x", ms=4.5, mew=1.1, color="#c0392b",
            label="$1.44\\times10^{20}$, whole window ($10^4$)", zorder=4)
    yy = np.geomspace(1.6, 26, 200)
    ax.plot(yy, 0.5 + 1.6 / yy, "-", color="0.25", lw=1.0, label="$1/2+1.6/y$", zorder=2)
    ax.axhline(0.5, color="0.6", lw=0.7, ls=":")
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 4, 10, 20])
    ax.set_xticklabels(["1", "2", "4", "10", "20"])
    ax.set_ylim(0.4, 2.25)
    ax.set_xlim(0.85, 26)
    ax.set_xlabel("normalised depth $y=h\\log(T/2\\pi)$")
    ax.set_ylabel("cutoff exponent $\\alpha$ needed")
    ax.legend(loc="upper right", handletextpad=0.3, borderaxespad=0.1, labelspacing=0.3, fontsize=7.5)
    ax.text(-0.2, 1.05, "a", transform=ax.transAxes, fontweight="bold", fontsize=10)
    # ---------------------------------------------------------------- (b)
    tr = cz["tr"]
    sel = (tr >= T0) & (tr <= T0 + WIDTH)
    for key, col, lab in (("H0.50", "#2f5d8a", "$H=0.5$"), ("H0.10", "#c0392b", "$H=0.1$")):
        bx.plot(tr[sel] - T0, cz[key][sel], color=col, lw=0.9, label=lab)
    bx.axhline(2.0, color="0.2", lw=0.8, ls="--", label="$C=2$")
    zz = w.zr[(w.zr >= T0) & (w.zr <= T0 + WIDTH)] - T0
    bx.plot(zz, np.full(len(zz), 0.72), "|", ms=6, color="0.35", mew=0.8)
    bx.text(0.15, 0.86, "zeros of the stretch", ha="left", va="bottom", fontsize=7.5, color="0.35")
    bx.set_xlim(0, WIDTH)
    bx.set_ylim(0.6, 3.35)
    bx.set_xlabel(f"$t-t_1-{T0:.0f}$")
    bx.set_ylabel("$C_{L,H}(t)$ from the primes, $\\alpha=1/2$")
    bx.legend(loc="upper right", ncol=3, handlelength=1.5, columnspacing=1.0, borderaxespad=0.1, fontsize=7.5)
    bx.text(-0.15, 1.05, "b", transform=bx.transAxes, fontweight="bold", fontsize=10)
    fig.savefig(out)
    return fig


if __name__ == "__main__":
    main()
    print("written", os.path.join(psc15.RESULTS, "fig_height21.pdf"))
