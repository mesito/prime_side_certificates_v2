"""necessity.py -- the constants of Theorem 17.4 (necessity of primes beyond sqrt(T/2pi) at fixed depth h).

For fixed 0 < h <= 1/2 and c >= 0, with L_T = (1/2) log(T/2pi) + c/h (i.e. alpha = 1/2 + c/y, y = h log(T/2pi)),
the failing set F_T = {t in [T,2T] : C_{L_T,h}(t) >= 2} satisfies
    liminf |F_T|/T >= ( 1/(2 sqrt k) - 2c/(h sqrt(2 A2)) )_+^2,
    k = 4 (1 + 1.5 e^{2c/h}) (2 + c4/A2^2),
    A2 = A2(h) = sum_{n>=2} Lambda(n)^2 n^{-1} sech^2(h log n),
    c4 = c4(h) = sum_p sum_{s>=2} ( sum_{a+b=s, a,b>=1} x_a x_b )^2,  x_j = log p * p^{-j/2} sech(h j log p).
The bound decreases when A2 decreases or c4 increases, so the script uses
    A2_lo : the sum over n <= 10^7 (positive terms), times (1 - 1e-9);
    c4_hi : the sum over p <= 10^6 with j <= jmax (p^{-jmax/2} < 1e-40), times (1 + 1e-9), plus the tail bound of
            Remark 16.2 for p > 10^6 (height21_moments.tail_c4) plus 1e-30 for the truncation in j.
c0(h) is the root of 1/(2 sqrt k(c)) = 2c/(h sqrt(2 A2)) (the right side increases and the left side decreases in c),
rounded down to 3 decimals; share0(h) = 1/(4 k(0)) = 1/(40 (2 + c4/A2^2)) is the bound at c = 0, rounded down.

Output: results/necessity.json
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import psc15                                   # noqa: E402
from height21_moments import tail_c4           # noqa: E402

HS = (0.5, 0.4, 0.3, 0.2, 0.1)
NMAX = 10 ** 7
P0 = 10 ** 6
REL = 1e-9


def A2_lower(h, ns, lps):
    x = np.log(ns)
    a2 = np.asarray(lps) ** 2 / ns / np.cosh(h * x) ** 2
    return float(np.sum(a2)) * (1 - REL)


def c4_upper(h, primes):
    tot = 0.0
    for p in primes:
        lp = math.log(p)
        jmax = int(math.ceil(184.0 / lp))           # p^{-jmax/2} <= e^{-92} < 1e-40
        j = np.arange(1, jmax + 1)
        x = lp * np.exp(-0.5 * j * lp) / np.cosh(h * j * lp)
        conv = np.convolve(x, x)
        tot += float(np.sum(conv ** 2))
    return tot * (1 + REL) + tail_c4(P0) + 1e-30


def k_of(c, h, A2, c4):
    return 4 * (1 + 1.5 * math.exp(2 * c / h)) * (2 + c4 / A2 ** 2)


def bound(c, h, A2, c4):
    v = 1 / (2 * math.sqrt(k_of(c, h, A2, c4))) - 2 * c / (h * math.sqrt(2 * A2))
    return max(v, 0.0) ** 2


def c0(h, A2, c4):
    f = lambda c: 1 / (2 * math.sqrt(k_of(c, h, A2, c4))) - 2 * c / (h * math.sqrt(2 * A2))
    lo, hi = 0.0, 1.0
    assert f(lo) > 0 > f(hi)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if f(mid) > 0:
            lo = mid
        else:
            hi = mid
    return lo


def main():
    ns, lps, _ = psc15.prime_powers(NMAX)
    ns = np.asarray(ns, dtype=float)
    primes = psc15.primes_upto(P0)
    rows = []
    for h in HS:
        A2 = A2_lower(h, ns, lps)
        c4 = c4_upper(h, primes)
        r = c0(h, A2, c4)
        share0 = bound(0.0, h, A2, c4)
        rows.append(dict(h=h, A2_lower=A2, c4_upper=c4, c4_over_A2sq=c4 / A2 ** 2, k0=k_of(0.0, h, A2, c4),
                         share0=share0, inv_share0=1 / share0, c0=r, c0_down=math.floor(r * 1000) / 1000,
                         share_at_c1p6=bound(1.6, h, A2, c4)))
        print(f"h={h:.2f}  A2>={A2:.4f}  c4<={c4:.4f}  share(c=0)>={share0:.5f} (1/{1/share0:.2f})  c0={r:.5f}")
    psc15.save_json("necessity.json", dict(NMAX=NMAX, P0=P0, rel=REL, rows=rows,
                                           note="Theorem 17.4: liminf |F|/T >= (1/(2 sqrt k) - 2c/(h sqrt(2 A2)))_+^2"))


if __name__ == "__main__":
    main()
