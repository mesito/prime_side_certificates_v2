"""height21_moments.py -- the explicit moment bounds of Theorem 16.1 and Corollary 16.4
evaluated at the parameters of the window at height 1.44e20 (L = (1/2) log(T/2pi), T = 2 pi e^{2L}).

For each H of the prime stream (results/height21_prime_a0.500_part*of2.npz) the script reads the
exact sums  S = sum a_n(H)  and  A2 = sum a_n(H)^2  (double precision; a relative margin of 1e-6 is
applied in the unfavourable direction) and bounds
    A1 = sum a_n/log n            <= S / log 2,
    sum a_n^2 (n + 1/2)           <= (5/4) psi0 N L,      psi(x) <= psi0 x, psi0 = 3  (Remark 16.2: theta(x) < x log 4),
    c4(L,H) = sum_p sum_s (sum_{a+b=s} x_a x_b)^2,  x_j = a_{p^j}(H)  (exact for p <= 1e6, tail bound below),
    E_A(H) = 2 H G* + 2/L + TV_[0,23](r) + sup_[0,23]|r|   (Arb, ladder_constants.py),
    V_H(1/2) <= (3 + 5/L) e^{L/2} + 1/L                   (Remark 16.2).
It writes results/height21_moments.json with the lower bound for the measure of the failing set
F = {t in [T,2T] : C_{L,H}(t) >= 2} of Corollary 16.4 and the uniform constant c4* of Remark 16.2.
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import psc15                    # noqa: E402

PSI0 = 3.0          # psi(x) <= log4 (x + sqrt(x) log2 x) <= 2.86 x  (Remark 16.2)
REL = 1e-6
P0 = 10 ** 6


def tail_c4(P):
    """sum_{n > P} (log n / (sqrt n - 1))^4 <= (1 - P^{-1/2})^{-4} int_P^inf log^4 x / x^2 dx."""
    l = math.log(P)
    integral = (l ** 4 + 4 * l ** 3 + 12 * l ** 2 + 24 * l + 24) / P
    return integral / (1 - P ** -0.5) ** 4


def c4_exact(L, H, primes):
    """sum over p <= P0 of sum_s (sum_{a+b=s} x_a x_b)^2 with x_j = a_{p^j}(H)."""
    tot = 0.0
    for p in primes:
        lp = math.log(p)
        jmax = int(L / lp - 1e-12)
        if jmax < 1:
            continue
        j = np.arange(1, jmax + 1)
        x = lp * np.exp(-0.5 * j * lp) * (1 - j * lp / L) / np.cosh(H * j * lp)
        conv = np.convolve(x, x)
        tot += float(np.sum(conv ** 2))
    return tot


def main():
    parts = [np.load(os.path.join(psc15.RESULTS, f"height21_prime_a0.500_part{p}of2.npz")) for p in (0, 1)]
    HS = parts[0]["H"]
    L, N, Lc = float(parts[0]["L"]), int(parts[0]["N"]), float(parts[0]["Lc"])
    s1 = sum(z["s1"] for z in parts)
    s2 = sum(z["s2"] for z in parts)
    T = 2 * math.pi * math.exp(2 * L)               # alpha = 1/2 exactly: e^{2L} = T/(2pi)
    primes = psc15.primes_upto(P0)
    c4star = float(np.sum((np.log(primes) / (np.sqrt(primes) - 1.0)) ** 4)) + tail_c4(P0)
    # E_A at this L (r on [0, 23] covers [0, L])
    import ladder_constants as lc
    G = lc.Gstar()
    tv, sup = lc.r_bounds(23)
    VH = (3 + 5 / L) * math.exp(L / 2) + 1 / L
    rows = []
    for i, H in enumerate(HS):
        H = float(H)
        S = s1[i] * (1 + REL)
        A2lo, A2hi = s2[i] * (1 - REL), s2[i] * (1 + REL)
        A1 = S / math.log(2)
        Sn = 1.25 * PSI0 * N * L
        c4 = c4_exact(L, H, primes) * (1 + REL) + tail_c4(P0)
        EA = 2 * H * G + 2 / L + tv + sup
        eT = EA / T + 4 * VH / T ** 2                  # e(t) <= e(T) on [T, 2T]
        B1 = 4 * A1 + EA * math.log(2) + 2 * VH / T
        E2 = 6 * math.pi * Sn + 4 / math.log(4) * S ** 2
        # second moment of Delta = -2P + eps  (Minkowski)
        m2lo = (math.sqrt(2 * T * A2lo - E2) - math.sqrt(T) * eT) ** 2
        m2hi = (math.sqrt(2 * T * A2hi + E2) + math.sqrt(T) * eT) ** 2
        # fourth moment: int (2P)^4 <= 16 int |D|^4 <= 16 (T + 3 pi (N^2 + 1/2)) (2 A2^2 + c4)
        m4hi = ((16 * (T + 3 * math.pi * (N ** 2 + 0.5)) * (2 * A2hi ** 2 + c4)) ** 0.25 + T ** 0.25 * eT) ** 4
        absD = m2lo ** 1.5 / math.sqrt(m4hi)          # int |Delta| >= m2^{3/2} / m4^{1/2}
        Flo = max(absD - B1, 0.0) ** 2 / (4 * m2hi)
        lim = A2lo ** 2 / (40 * (2 * A2hi ** 2 + c4))  # the T -> infinity form with T + 3 pi N^2 <= 5T/2
        rows.append(dict(H=H, y=H * Lc, S=S, A2=s2[i], A1_bound=A1, sum_n_a2_bound=Sn, c4=c4, E_A=EA, V_half_bound=VH,
                         B1=B1, E2=E2, m2_over_T=(m2lo / T, m2hi / T), m4_over_T=m4hi / T,
                         F_fraction_lower=Flo / T, F_fraction_limit_form=lim,
                         sd_from_A2=math.sqrt(2 * s2[i]) / L))
        print(f"H={H:.2f} y={H*Lc:6.2f}  S={S:9.2f} A2={s2[i]:8.4f} c4={c4:7.4f}  E_A={EA:.4f}"
              f"  |F|/T >= {Flo / T:.5f}  (limit form {lim:.5f})  sd sqrt(2A2)/L = {math.sqrt(2*s2[i])/L:.5f}", flush=True)
    out = dict(L=L, N=N, calL=Lc, T=T, psi0=PSI0, P0=P0, c4_star=c4star, Gstar=G, TV_r_0_23=tv, sup_r_0_23=sup,
               rows=rows)
    psc15.save_json("height21_moments.json", out)
    print("c4* =", c4star)
    print("DONE")


if __name__ == "__main__":
    main()
