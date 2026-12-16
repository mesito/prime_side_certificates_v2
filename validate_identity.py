"""validate_identity.py -- double-precision checks of Sections 13-14 (not part of any proof).

(a) Theorem 13.2: the zero side (1/L) sum_rho K^_H(gamma_rho - t), computed from the first
    2 001 052 zeros (Odlyzko, zeros6) with a mean-density tail, against the prime side
    computed from the prime powers n <= e^L; and the measured sizes of J_1 - J_2 and of the
    pole term against the certified constants E_A and 4 V_H(1/2).
(b) Lemma 13.3: the inequalities (F2), (F3), (F4) and 1 - sinc^2 <= theta^2/3 on
    random parameters.
Output: results/validate_identity.json
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import psc15


def khat_far(v, L, H):
    """K^_H(v) for large |v|: four integrations by parts (error O(v^-6))."""
    s = 1 / math.cosh(H * L)
    th = math.tanh(H * L)
    s1 = -H * s * th
    s2 = H * H * s * (2 * th * th - 1)
    s3 = H ** 3 * s * th * (5 - 6 * th * th)
    k1L, k2L, k3L, k4L = -s / L, -2 * s1 / L, -3 * s2 / L, -4 * s3 / L
    k10, k30 = -1.0 / L, 3 * H * H / L
    c, sn = np.cos(v * L), np.sin(v * L)
    return 2 * ((k1L * c - k10) / v ** 2 - k2L * sn / v ** 3 - (k3L * c - k30) / v ** 4 + k4L * sn / v ** 5)


def khat_all(v, L, H, vnear=250.0):
    v = np.abs(np.asarray(v, float))
    out = np.empty(v.shape)
    near = v <= vnear
    if near.any():
        out[near] = psc15.Khat(v[near], L, H)
    out[~near] = khat_far(v[~near], L, H)
    return out


def zero_side(t, L, H, Z):
    G = Z[-1]
    s = np.sum(khat_all(Z - t, L, H)) + np.sum(khat_all(Z + t, L, H))
    # mean-density tail beyond the list (both signs), leading term 2/(L v^2) of K^_H
    D = G - t
    up = (math.log(G / (2 * math.pi)) / D + math.log(1 + t / D) / t) / (2 * math.pi)
    D2 = G + t
    dn = (math.log(G / (2 * math.pi)) / D2 - math.log(1 - t / D2) / t) / (2 * math.pi)
    return (s + 2.0 / L * (up + dn)) / L


def part_a(L=11):
    Z = psc15.load_zeros6()
    ns, lps, _ = psc15.prime_powers(math.exp(L))
    consts = psc15.load_json(f"ladder_constants_L{L}.json")
    ts = np.linspace(14.5, 2000.7, 24)
    rows = []
    for m in (500, 310, 106):
        H = m / 1000
        P = psc15.prime_sum_direct(ts, L, H, ns, lps)
        main = psc15.main_term(ts, L, H, pole=True)
        nopole = psc15.main_term(ts, L, H, pole=False)
        prime = (main - 2 * P) / L
        zero = np.array([zero_side(t, L, H, Z) for t in ts])
        J = nopole - np.log(ts / (2 * np.pi))          # J_1 - J_2
        pole = main - nopole
        c = consts["levels"][str(m)]
        rows.append(dict(H=H, max_abs_zero_minus_prime=float(np.max(np.abs(zero - prime))),
                         max_J_times_t=float(np.max(np.abs(J) * ts)), E_A=c["E_A"],
                         max_pole_times_t2=float(np.max(np.abs(pole) * ts ** 2)), four_V_half=4 * c["V_half"]))
        print(rows[-1], flush=True)
    return dict(L=L, n_zeros=int(len(Z)), t_min=float(ts[0]), t_max=float(ts[-1]), n_points=len(ts), rows=rows)


def V_float(L, H, y, n=4000):
    x, w = psc15.gl_panels(0.0, L, n // 20)
    th, ty = np.tanh(H * x), np.tanh(y * x)
    om = np.cosh(y * x) / np.cosh(H * x)
    d1 = y * ty - H * th
    w2 = (1 - x / L) * om * (y * y - H * H - 2 * H * th * d1) - 2 / L * om * d1
    return (1 + math.cosh(y * L) / math.cosh(H * L)) / L + float(np.sum(w * np.abs(w2)))


def part_b(n=4000, seed=15):
    rng = np.random.default_rng(seed)
    f2, f3, f4, sc = math.inf, math.inf, 0.0, 0.0
    for _ in range(n):
        L = rng.uniform(6, 14)
        H = rng.uniform(0.05, 0.5)
        # (F2): pair of depth y <= H, any offset
        y = rng.uniform(0, H)
        u = rng.uniform(0, 30)
        f2 = min(f2, 2 * float(psc15.Khat(u, L, H, y)[0]) / L)
        # (F3): depth in [H - eta, H], |u| <= pi/(2L)
        eta = rng.uniform(0, min(H, 0.2))
        y = rng.uniform(H - eta, H)
        u = rng.uniform(0, math.pi / (2 * L))
        lhs = 2 * float(psc15.Khat(u, L, H, y)[0]) / L
        f3 = min(f3, lhs - (2 * np.sinc(u * L / (2 * np.pi)) ** 2 - 2.0 / 3.0 * eta * L))
        # (F4): depth y > H at distance d
        if H < 0.5:
            y = rng.uniform(H, 0.5)
            d = rng.uniform(0.5, 50)
            f4 = max(f4, abs(2 * float(psc15.Khat(d, L, H, y)[0]) / L) / (4 * V_float(L, H, y) / (L * d * d)))
        th = rng.uniform(1e-3, 6)
        sc = max(sc, (1 - np.sinc(th / np.pi) ** 2) / (th * th / 3))
    r = dict(n=n, F2_min_pair=f2, F3_min_margin=f3, F4_max_ratio=f4, sinc_max_ratio=float(sc))
    print(r)
    return r


if __name__ == "__main__":
    out = dict(theorem_A=part_a(), lemmas=part_b())
    psc15.save_json("validate_identity.json", out)
