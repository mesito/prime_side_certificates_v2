"""dirichlet_L.py -- the one-line criterion for Dirichlet L-functions (Section 15; double
precision; numerical observations, not certificates).

For a primitive character chi mod q of parity a the counting function is
    C^chi_{L,H}(t) = (1/L) sum_rho K^_H(gamma_rho - t)                      (zeros of L(s,chi))
                   = [ Main^chi_{L,H}(t) - 2 Re sum_{n<=e^L} a_n(H) chi(n) n^{-it} ] / L,
    Main^chi = log(q/pi) + int_0^L [e^{-2x}/x - k_H(x) cos(tx) e^{(1/2-a)x}/sinh x] dx + E_1(2L)
(Proposition 15.1).  Parts:
  closure   prime side against zeros found with python-flint (hardy_z), q = 5 and 13
  scan5     q = 5, chi(2) = i, 10 <= t <= 200
  dh        the two Euler components at the two lowest off-line zeros of Davenport-Heilbronn
  bigq      q = 1 000 003 (above the range q <= 400 000 of Platt's GRH verification), |t| <= 10
Output: results/dirichlet_L.json
"""
import math
import os
import sys
import time

import numpy as np
from scipy.special import digamma

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import psc15
from validate_identity import khat_all


def primitive_root(q):
    n, fs, p = q - 1, [], 2
    while p * p <= n:
        if n % p == 0:
            fs.append(p)
            while n % p == 0:
                n //= p
        p += 1
    if n > 1:
        fs.append(n)
    g = 2
    while any(pow(g, (q - 1) // f, q) == 1 for f in fs):
        g += 1
    return g


class Char:
    """chi_j(g^k) = exp(2 pi i j k/(q-1)) for a prime q with primitive root g."""
    def __init__(self, q, j):
        self.q, self.j = q, j
        self.g = primitive_root(q)
        ind = np.zeros(q, dtype=np.int64)
        x = 1
        for k in range(q - 1):
            ind[x] = k
            x = x * self.g % q
        self.ind = ind
        self.parity = j % 2                      # chi(-1) = (-1)^j
        self.conrey = pow(self.g, j, q)          # Conrey label, chi = chi_q(conrey, .)

    def __call__(self, ns):
        r = np.asarray(ns) % self.q
        v = np.exp(2j * np.pi * ((self.j * self.ind[r]) % (self.q - 1)) / (self.q - 1))
        return np.where(r == 0, 0.0, v)


def C_prime(chi, t, L, H, ns=None, lps=None, panels=600):
    if ns is None:
        ns, lps, _ = psc15.prime_powers(math.exp(L))
    P = psc15.prime_sum_direct(t, L, H, ns, lps, chi=chi(ns)) if len(ns) else 0.0
    main = psc15.main_term(t, L, H, q=chi.q, parity=chi.parity, pole=False, panels=panels)
    return (main - 2 * P) / L


def zeros_flint(q, conrey, T, step=0.02):
    """positive ordinates <= T of the zeros of L(s, chi_q(conrey,.)) on the critical line,
    from sign changes of the Hardy Z-function (python-flint), refined by bisection."""
    import flint
    c = flint.dirichlet_char(q, conrey)
    f = lambda t: float(c.hardy_z(flint.acb(t)).real.mid())
    ts = np.arange(step / 2, T + step, step)
    vs = np.array([f(float(t)) for t in ts])
    zs = []
    for i in np.flatnonzero(vs[1:] * vs[:-1] < 0):
        a, b, fa = float(ts[i]), float(ts[i + 1]), vs[i]
        for _ in range(46):
            m = 0.5 * (a + b)
            fm = f(m)
            if fa * fm <= 0:
                b = m
            else:
                a, fa = m, fm
        zs.append(0.5 * (a + b))
    return np.array(zs)


def closure(R=600.0):
    rows = []
    cache = {}
    for q, j, t in [(5, 1, 30.0), (5, 1, 100.0), (5, 1, 200.0), (5, 2, 100.0), (13, 1, 40.0)]:
        chi = Char(q, j)
        cb = Char(q, (q - 1 - j) % (q - 1))
        for c in (chi, cb):
            if (q, c.conrey) not in cache:
                cache[(q, c.conrey)] = zeros_flint(q, c.conrey, R)
        zp, zm = cache[(q, chi.conrey)], cache[(q, cb.conrey)]
        n_found = len(zp) + len(zm)
        n_smooth = R / math.pi * math.log(q * R / (2 * math.pi * math.e))
        L = 0.9 * math.log(q * t / (2 * math.pi))
        for H in (0.1, 0.3):
            s = np.sum(khat_all(zp - t, L, H)) + np.sum(khat_all(zm + t, L, H))
            D, D2 = R - t, R + t
            lg = math.log(q * R / (2 * math.pi))
            tail = 2.0 / L * ((lg / D + math.log(1 + t / D) / t) + (lg / D2 - math.log(1 - t / D2) / t)) / (2 * math.pi)
            cz = (s + tail) / L
            cp = float(C_prime(chi, t, L, H)[0])
            rows.append(dict(q=q, j=j, parity=chi.parity, t=t, H=H, L=L, C_prime=cp, C_zero=float(cz),
                             diff=float(abs(cp - cz)), zeros_found=n_found, zeros_smooth=n_smooth))
            print(rows[-1], flush=True)
    return rows


def scan5():
    chi = Char(5, 1)
    ts = np.arange(10.0, 200.0 + 1e-9, 0.1)
    hs = [0.05, 0.10, 0.20, 0.30, 0.49]
    rows = []
    for al in [0.5, 0.75, 0.9, 1.0, 1.25, 1.5]:
        C = np.empty((len(hs), len(ts)))
        for k, t in enumerate(ts):
            L = al * math.log(5 * t / (2 * math.pi))
            ns, lps, _ = psc15.prime_powers(math.exp(L))
            for i, h in enumerate(hs):
                C[i, k] = C_prime(chi, t, L, h, ns, lps, panels=200)[0]
        Lr = [al * math.log(5 * t / (2 * math.pi)) for t in (10.0, 200.0)]
        rows.append(dict(alpha=al, X_min=math.exp(Lr[0]), X_max=math.exp(Lr[1]), centres=len(ts),
                         rho_min=[float(2 / C[i].max()) for i in range(len(hs))],
                         share_fail=[float(np.mean(C[i] >= 2)) for i in range(len(hs))],
                         median_rho_over_2alpha=float(np.median(2 / C[1]) / (2 * al)), hs=hs))
        print(rows[-1], flush=True)
    return rows


def dh():
    rows = []
    for t, h0 in [(85.699348, 0.308517), (114.163343, 0.150830)]:
        for j in (1, 3):
            chi = Char(5, j)
            r = {}
            for al in [0.5, 0.75, 0.9, 1.0, 1.5, 2.0]:
                L = al * math.log(5 * t / (2 * math.pi))
                r[str(al)] = float(2 / C_prime(chi, t, L, h0)[0])
            rows.append(dict(t=t, h0=h0, j=j, rho_top=r))
            print(rows[-1], flush=True)
    return rows


def bigq(q=1000003):
    ts = np.arange(-10.0, 10.0 + 1e-9, 0.05)
    hs = [0.05, 0.10, 0.20, 0.30, 0.49]
    chars = {"order q-1": Char(q, 1), "real": Char(q, (q - 1) // 2)}
    rows = []
    for th in [0.6, 0.75, 0.9, 1.0]:
        L = th * math.log(q)
        ns, lps, _ = psc15.prime_powers(math.exp(L))
        for name, chi in chars.items():
            cv = chi(ns)
            rmin, share, r0 = [], [], []
            for h in hs:
                P = psc15.prime_sum_direct(ts, L, h, ns, lps, chi=cv)
                main = psc15.main_term(ts, L, h, q=q, parity=chi.parity, pole=False, panels=400)
                C = (main - 2 * P) / L
                rmin.append(float(2 / C.max()))
                share.append(float(np.mean(C >= 2)))
                r0.append(float(2 / C[len(ts) // 2]))
            rows.append(dict(q=q, character=name, parity=chi.parity, theta=th, X=math.exp(L), prime_powers=int(len(ns)),
                             alpha_eff=[L / math.log(q * 10 / (2 * math.pi)), L / (math.log(q / math.pi) + float(digamma(0.25 + chi.parity / 2)))],
                             centres=len(ts), hs=hs, rho_min=rmin, share_fail=share, rho_at_0=r0))
            print(rows[-1], flush=True)
    return rows


if __name__ == "__main__":
    t0 = time.time()
    out = dict(closure=closure(), scan5=scan5(), dh=dh(), bigq=bigq())
    out["seconds"] = round(time.time() - t0, 1)
    psc15.save_json("dirichlet_L.json", out)
