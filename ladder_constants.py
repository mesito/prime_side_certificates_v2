"""ladder_constants.py -- certified constants of Theorem 13.2 (exact prime side) and
Lemma 14.1 (far zeros), in Arb ball arithmetic (python-flint).

    G*        >= sup_{z>0} (1 - sech z)/z
    TV(r)     >= int_0^L |r'(x)| dx,  sup|r| >= sup_{[0,L]} |r|,   r(x) = e^{x/2}/sinh x - 1/x
    E_A(H)     = 2 H G* + 2/L + TV(r) + sup|r|                       (|J_1 - J_2| <= E_A/t)
    V_H(y)    >= (1 + cosh(yL)/cosh(HL))/L + int_0^L |W''|,  W = (1-x/L) cosh(yx)/cosh(Hx)
    V*_H      >= sup_{H <= y <= 1/2} V_H(y)

Every number written to results/ladder_constants_L{L}.json is an upper bound obtained from
upper end points of balls (outward rounding); intervals of x, z, y are covered by cells
represented as balls.
Usage:  python ladder_constants.py [L]
"""
import sys
import time

from flint import arb, ctx

import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import psc15

ctx.prec = 80


def ball(a, b):
    """ball containing [a, b] (a, b arb or exact)"""
    a, b = arb(a), arb(b)
    return a.union(b)


def up(x):
    """a double >= the upper end point of the ball x"""
    import math
    return math.nextafter(float(arb(x).upper()), math.inf)


def Gstar():
    # phi(z) = (1 - sech z)/z ; phi <= z/2 for z <= 25/256 and phi <= 1/z for z >= 20
    best = arb(25) / 512
    best = max(up(best), 0.05)
    for k in range(25, 20 * 256):
        z = ball(arb(k) / 256, arb(k + 1) / 256)
        best = max(best, up((1 - 1 / z.cosh()) / z))
    return best


def r_series(x):
    """r and r' on [0, 1/2] from r = n1/s (see Section 14.3 of the paper); truncation error < 1e-30 added."""
    n1 = arb(0); dn1 = arb(0); s = arb(0); ds = arb(0)
    f = arb(1)
    for j in range(1, 26):
        f = f * 2 * j                      # 2^j j!
        n1 += x ** (j - 1) / f
        if j >= 2:
            dn1 += (j - 1) * x ** (j - 2) / f
    f = arb(1)
    for i in range(0, 13):
        if i > 0:
            f = f * (2 * i) * (2 * i + 1)  # (2i+1)!
            n1 -= x ** (2 * i - 1) / f
            dn1 -= (2 * i - 1) * x ** (2 * i - 2) / f
            ds += (2 * i) * x ** (2 * i - 1) / f
        s += x ** (2 * i) / f
    e = arb(0, 1e-30)
    n1, dn1, s, ds = n1 + e, dn1 + e, s + e, ds + e
    return n1 / s, (dn1 * s - n1 * ds) / (s * s)


def r_direct(x):
    eh = (x / 2).exp()
    sh = x.sinh()
    return eh / sh - 1 / x, 1 / (x * x) - eh * (x.cosh() - sh / 2) / (sh * sh)


def r_bounds(L, cells=512):
    tv = 0.0
    sup = 0.0
    n = int(L * cells)
    assert n == L * cells
    for k in range(n):
        x = ball(arb(k) / cells, arb(k + 1) / cells)
        r, dr = r_series(x) if k < cells // 2 else r_direct(x)
        tv += up(abs(dr)) / cells
        sup = max(sup, up(abs(r)))
    return tv * (1 + 1e-12), sup


def V_piece(L, H, y, cells=256):
    """upper bound for V_H(y), y a ball: (1+R)/L + sum_cells sup|W''| dx."""
    n = int(L) * cells
    L = arb(int(L))
    R = (y * L).cosh() / (H * L).cosh()
    tot = 0.0
    for k in range(n):
        x = ball(arb(k) / cells, arb(k + 1) / cells)
        th = (H * x).tanh()
        ty = (y * x).tanh()
        om = (y * x).cosh() / (H * x).cosh()
        d1 = y * ty - H * th
        w2 = (1 - x / L) * om * (y * y - H * H - 2 * H * th * d1) - (arb(2) / L) * om * d1
        tot += up(abs(w2)) / cells
    return up((1 + R) / L) + tot * (1 + 1e-12)


def main(L=11):
    t0 = time.time()
    Lb = arb(L)
    G = Gstar()
    tv, sup = r_bounds(L)
    out = {"L": L, "prec_bits": ctx.prec, "Gstar": G, "TV_r": tv, "sup_r": sup, "levels": {}}
    half = arb(1) / 2
    for m in psc15.LEVELS_M[:-1]:              # kernel levels h_0 .. h_{J-1}
        H = arb(m) / 1000
        EA = up(2 * H * arb(G) + arb(2) / Lb + arb(tv) + arb(sup))
        # at H = 1/2 the profile is W = 1 - x/L exactly: V = 2/L
        Vhalf = up(arb(2) / Lb) if m == 500 else V_piece(L, H, half)
        Vsup = 0.0
        if m < 500:
            # y-pieces of width 1/128 covering [H, 1/2]
            lo = H
            while True:
                hi = lo + arb(1) / 128
                last = bool(hi >= half) or not bool(hi < half)
                if last:
                    hi = half
                Vsup = max(Vsup, V_piece(L, H, ball(lo, hi), cells=128))
                if last:
                    break
                lo = hi
        out["levels"][str(m)] = {"E_A": EA, "V_half": Vhalf, "V_sup": Vsup}
        print(f"H={m/1000:.3f}  E_A<={EA:.6f}  V_H(1/2)<={Vhalf:.6f}  V*_H<={Vsup:.6f}", flush=True)
    out["seconds"] = round(time.time() - t0, 1)
    print("G* <=", G, " TV(r) <=", tv, " sup|r| <=", sup, " time", out["seconds"])
    psc15.save_json(f"ladder_constants_L{L}.json", out)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 11)
