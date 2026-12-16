"""limit_model.py -- Monte Carlo estimate of the limiting failing share p_inf(c, h) of Theorem 17.5; Table 26 of the paper.

NOT part of any proof.  Theorem 17.5 proves that for fixed 0 < h <= 1/2 and real c, with L_T = (1/2) log(T/2pi) + c/h,
the share of [T, 2T] on which the one-line criterion fails (C_{L_T,h}(t) >= 2) converges, as T -> infinity, to
    p_inf(c, h) = Prob[ -2 Y + log(1 + U) >= 2c/h ],
    Y := sum_p sum_{j>=1} x_j(p) cos(2 pi j Theta_p),     x_j(p) = log p * p^{-j/2} * sech(h j log p),
with independent Theta_p (p prime) and U, all uniform on [0, 1], and that p_inf(c, h) > 0 for every c.
(x_j(p) is the limit of a_{p^j}(h) as L -> infinity; Theta_p stands for t log p / 2 pi mod 1 and U for t/T - 1.)
This script estimates p_inf(c, h) by sampling:
    * primes p < P0 = 3000: Theta_p sampled; harmonics j = 1, 2, 3 exactly for all of them (Chebyshev polynomials),
      j >= 4 exactly for p < 60 (until x_j < 1e-10);
    * everything else (primes P0 <= p <= 10^7 with all their harmonics, the harmonics j >= 4 of 60 <= p < P0, and the
      primes beyond 10^7 through the integral  2 e^{-2h u0} (u0/(2h) + 1/(4h^2)), u0 = log 10^7, of the prime number
      theorem) enters as one centred Gaussian variable with the same variance (1/2) sum x_j(p)^2  (an approximation).
The standard deviation of -2Y is compared with sqrt(2 A_2(h)) (Theorem 16.1(ii) in the limit; A_2 from necessity.py).
The column "share_at_T" is the same probability without the term log(1 + U) (the threshold at t = T).

Output: results/limit_model.json          (about 50 s on one core; seed fixed)
"""
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import psc15                                   # noqa: E402

HS = (0.5, 0.4, 0.3)
CS = (0.0, 0.5, 1.0, 1.6, 2.0)
P0 = 3000
PSMALL = 60
PMAX = 10 ** 7
NSAMP = 2_000_000
CHUNK = 100_000
SEED = 20261216


def xj(p, j, h):
    lp = np.log(p)
    e = np.exp(-h * j * lp)                    # sech(x) = 2 e^{-x} / (1 + e^{-2x}), no overflow
    return lp * np.exp(-0.5 * j * lp) * 2 * e / (1 + e * e)


def model(h, rng):
    primes = np.asarray(psc15.primes_upto(PMAX), dtype=np.float64)
    head = primes[primes < P0]
    tail = primes[primes >= P0]
    small = head < PSMALL
    c1, c2, c3 = (xj(head, j, h).astype(np.float32) for j in (1, 2, 3))
    hi = []                                    # harmonics j >= 4 of the primes below PSMALL
    j = 4
    while True:
        x = xj(head[small], j, h)
        if x.max() < 1e-10:
            break
        hi.append(x.astype(np.float32))
        j += 1
    jtop = j
    # variance of the Gaussian remainder
    var = 0.0
    for j in range(1, 40):
        var += 0.5 * float(np.sum(xj(tail, j, h) ** 2))
    for j in range(4, 40):
        var += 0.5 * float(np.sum(xj(head[~small], j, h) ** 2))
    for j in range(jtop, 400):
        var += 0.5 * float(np.sum(xj(head[small], j, h) ** 2))
    u0 = math.log(PMAX)
    var_pnt = 2 * math.exp(-2 * h * u0) * (u0 / (2 * h) + 1 / (4 * h * h))
    var += var_pnt
    out = np.empty(NSAMP, dtype=np.float64)
    two_pi = np.float32(2 * math.pi)
    for i in range(0, NSAMP, CHUNK):
        th = rng.random((CHUNK, head.size), dtype=np.float32) * two_pi
        c = np.cos(th)
        y = (c @ c1).astype(np.float64)
        c_sq = c * c
        y += (2 * c_sq - 1) @ c2
        y += ((4 * c_sq - 3) * c) @ c3
        cs = c[:, small].astype(np.float64)
        tkm, tk = 2 * cs * cs - 1, (4 * cs * cs - 3) * cs      # T_2, T_3
        for x in hi:                                           # T_4, T_5, ...
            tkm, tk = tk, 2 * cs * tk - tkm
            y += tk @ x
        y += rng.standard_normal(CHUNK) * math.sqrt(var)
        out[i:i + CHUNK] = -2 * y
    return out, var, var_pnt, int(head.size)


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    try:
        nec = {r["h"]: r["A2_lower"] for r in psc15.load_json("necessity.json")["rows"]}
    except Exception:
        nec = {}
    rows = []
    for h in HS:
        d, var, var_pnt, nhead = model(h, rng)
        u = rng.random(NSAMP)
        shift = np.log1p(u)
        row = dict(h=h, sd=float(d.std()), sd_theory=(math.sqrt(2 * nec[h]) if h in nec else None),
                   gaussian_variance_share=4 * var / float(d.var()), pnt_tail_variance=4 * var_pnt,
                   primes_sampled=nhead, cells=[])
        for c in CS:
            k = int(np.count_nonzero(d >= 2 * c / h - shift))
            k0 = int(np.count_nonzero(d >= 2 * c / h))
            p = k / NSAMP
            row["cells"].append(dict(c=c, threshold=2 * c / h, count=k, share=p,
                                     stderr=math.sqrt(max(p * (1 - p), 1e-30) / NSAMP),
                                     count_at_T=k0, share_at_T=k0 / NSAMP))
        rows.append(row)
        print(f"h={h}: sd(-2Y)={row['sd']:.4f}"
              + (f" (sqrt(2 A2) >= {row['sd_theory']:.4f})" if row["sd_theory"] else "")
              + "  shares: " + "  ".join(f"c={x['c']:g}: {x['share']:.3e} ({x['count']})" for x in row["cells"]), flush=True)
    psc15.save_json("limit_model.json", dict(samples=NSAMP, seed=SEED, P0=P0, PSMALL=PSMALL, PMAX=PMAX, hs=list(HS),
                                             cs=list(CS), rows=rows, seconds=time.time() - t0,
                                             note="Monte Carlo estimate of the limiting share p_inf(c,h) of Theorem 17.5 (Table 26); not part of any proof"))


if __name__ == "__main__":
    main()
