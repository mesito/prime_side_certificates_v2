"""plot_cert21.py -- Figure 17.1: the zero-free region at height 1.44e20 proved by the two ladders of Theorem 17.1.

Reads cert21/ladder_L26p76.json and cert21/ladder_L27p73.json.  Rung i of a ladder excludes the zeros with
beta >= 1/2 + h_i and gamma in [t0 + a_i, t0 + b_i], t0 = B21 + 1243 (and, by symmetry, beta <= 1/2 - h_i).
For each ladder the lower boundary of the union of these rectangles is drawn.  Dashed: the zero-free region
beta < 1 - 1/(4.896 log t) of Bellotti-Trudgian-Yang (2026) at this height.  Bracket: Odlyzko's window of 10^4 zeros
(for comparison only; it is not used in the proofs).
Output: results/fig_cert21.pdf
"""
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
B21 = 144176897509546973000
OFF = 1243.0
WIN = (538.498, 1947.742)                 # first and last zero of Odlyzko's table zeros4, minus B21
R_BTY = 4.896


def boundary(rows, xs):
    b = np.ones_like(xs)
    for r in rows:
        m = (xs >= OFF + r["a"]) & (xs <= OFF + r["b"])
        b[m] = np.minimum(b[m], 0.5 + r["h"])
    return b


def window_bound(rows):
    """smallest 1/2 + h_i over the rungs whose interval contains the whole window (rounded up to 4 decimals)."""
    hs = [r["h"] for r in rows if OFF + r["a"] <= WIN[0] and OFF + r["b"] >= WIN[1]]
    return math.ceil((0.5 + min(hs)) * 1e4) / 1e4


def main(out=os.path.join(HERE, "results", "fig_cert21.pdf")):
    lad = [json.load(open(os.path.join(HERE, "cert21", f))) for f in ("ladder_L26p76.json", "ladder_L27p73.json")]
    xs = np.linspace(-4700, 7200, 47601)
    b1, b2 = boundary(lad[0]["rows"], xs), boundary(lad[1]["rows"], xs)
    t = B21 + OFF
    beta_bty = 1 - 1 / (R_BTY * math.log(t))
    w1, w2 = window_bound(lad[0]["rows"]), window_bound(lad[1]["rows"])
    f1 = math.ceil((0.5 + lad[0]["rows"][-1]["h"]) * 1e4) / 1e4
    f2 = math.ceil((0.5 + lad[1]["rows"][-1]["h"]) * 1e4) / 1e4
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    c1, c2 = "#8172B3", "#1f3b66"
    ax.fill_between(xs, b2, 1.0, color="#4C72B0", alpha=0.28, lw=0)
    ax.plot(xs, b1, color=c1, lw=1.0)
    ax.plot(xs, b2, color=c2, lw=1.1)
    ax.axhline(beta_bty, color="0.35", lw=0.8, ls="--")
    ax.text(4300, beta_bty - 0.006, f"zero-free region of [BTY]: β < {math.ceil(beta_bty * 1e4) / 1e4:.4f}",
            fontsize=7, color="0.25", va="top", ha="center")
    ax.annotate("", xy=(WIN[0], 0.53), xytext=(WIN[1], 0.53), arrowprops=dict(arrowstyle="<->", color="0.2", lw=0.8))
    ax.text(OFF, 0.537, "Odlyzko's window", ha="center", fontsize=7, color="0.2")
    ax.text(-2700, 0.958, "primes < 4.2·10¹¹", fontsize=7, color=c1, ha="center", va="bottom")
    ax.text(-2700, 0.915, "primes < 1.1·10¹²", fontsize=7, color=c2, ha="center", va="top")
    ax.annotate(f"β ≥ {w1:.4f} on the window", xy=(2000, w1), xytext=(3500, 0.80), fontsize=7, color=c1,
                arrowprops=dict(arrowstyle="-", color=c1, lw=0.6))
    ax.annotate(f"β ≥ {w2:.4f} on the window", xy=(1900, w2), xytext=(3500, 0.74), fontsize=7, color=c2,
                arrowprops=dict(arrowstyle="-", color=c2, lw=0.6))
    ax.annotate(f"β ≥ {f2:.4f}", xy=(OFF, f2), xytext=(-1500, 0.70), fontsize=7, color=c2,
                arrowprops=dict(arrowstyle="-", color=c2, lw=0.6))
    ax.set_xlim(-4700, 7200)
    ax.set_ylim(0.5, 1.0)
    ax.set_xlabel("γ − 144 176 897 509 546 973 000")
    ax.set_ylabel("β = Re ρ")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return dict(beta_bty=beta_bty, window=(w1, w2), final=(f1, f2))


if __name__ == "__main__":
    print(main())
