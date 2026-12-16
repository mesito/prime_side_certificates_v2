"""optimal_checks.py -- numerical checks of Section 12 (optimal certificates), double precision.

(a) Proposition 12.9 (mean density, G = calL * I): the closed forms
        mu_+     = alpha (1 + shc(alpha y)),        rho_top = 2 alpha,
        res(t)   = (alpha/2) [ sqrt((3 + shc t)^2 - 16 shc(t/2)^2) + shc t - 1 ],   t = alpha y,
    against the eigenvalues of the corresponding finite-rank forms in a Legendre basis, and the
    cosh-Turan inequality  <c,V>^2 - <s,V>^2 <= ||c||^2 ||V||^2  on random V.
(b) Proposition 12.7 at the hardest sites of the ladder (L = 11): rho_top of the optimal kernel
    (zero-side Gram, zeros6) against 2/C of the box kernel.
Output: results/optimal_checks.json
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import psc15
import block_scan


def shc(x):
    return math.sinh(x) / x if x else 1.0


def part_a(calL=21.018, N=64):
    rows = []
    rng = np.random.default_rng(12)
    for al, y in [(0.5, 2.0), (0.9, 3.0), (1.0, 1.0), (1.3, 2.1)]:
        L = al * calL
        h = y / calL
        x, w = psc15.gl_panels(-L / 2, L / 2, 40)
        P = np.polynomial.legendre.legvander(2 * x / L, N - 1) * np.sqrt((2 * np.arange(N) + 1) / L)
        c = P.T @ (w * np.cosh(h * x))
        s = P.T @ (w * np.sinh(h * x))
        e = P.T @ w
        mu_num = float(np.linalg.eigvalsh(2 * (np.outer(c, c) - np.outer(s, s)) / calL)[-1])
        res_num = float(np.linalg.eigvalsh(2 * (np.outer(c, c) - np.outer(s, s) - np.outer(e, e)) / calL)[-1])
        t = al * y
        mu = al * (1 + shc(t))
        res = al / 2 * (math.sqrt((3 + shc(t)) ** 2 - 16 * shc(t / 2) ** 2) + shc(t) - 1)
        V = rng.standard_normal((2000, N))
        turan = float(np.max(((V @ c) ** 2 - (V @ s) ** 2) / np.sum(V * V, axis=1)) / (c @ c))
        rows.append(dict(alpha=al, y=y, mu_closed=mu, mu_numeric=mu_num, res_closed=res, res_numeric=res_num,
                         rho_top=float(2 * (e @ e) / calL), two_alpha=2 * al, turan_max_ratio=turan,
                         turan_const=float(c @ c), turan_const_closed=L / 2 * (1 + shc(h * L))))
        print(rows[-1])
    return rows


def part_b(L=11.0):
    Z = psc15.load_zeros6()
    ns, lps, _ = psc15.prime_powers(math.exp(L))
    rows = []
    for t in (7005.08, 4990.40, 5229.22, 7563.50):
        calL = math.log(t / (2 * math.pi))
        for H in (0.106, 0.20):
            g = block_scan.Gram(L, H, calL)
            i0, i1 = np.searchsorted(Z, [t - block_scan.RV - 2, t + block_scan.RV + 2])
            ropt, rbox = g.rho(Z[i0:i1] - t)
            cprime = float((psc15.main_term(t, L, H)[0] - 2 * psc15.prime_sum_direct(t, L, H, ns, lps)[0]) / L)
            rows.append(dict(t=t, H=H, alpha=L / calL, C_prime_side=cprime, rho_box_prime=2 / cprime,
                             rho_box_gram=float(rbox), rho_opt=float(ropt), gain=float(ropt / rbox)))
            print(rows[-1])
    return rows


if __name__ == "__main__":
    psc15.save_json("optimal_checks.json", dict(mean_density=part_a(), ladder_sites=part_b()))
