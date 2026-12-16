"""height21.py -- shared definitions for Section 16 (the one-line criterion at height 10^21).

Data: Odlyzko's table zeros4, the zeros numbered 10^21 + 1 ... 10^21 + 10^4, given as offsets
gamma - B with B = 144 176 897 509 546 973 000 (eight decimals, probable precision 1e-6).
The list is not certified and the Riemann hypothesis is not verified at this height: every
computation with these zeros is a numerical observation, not a certificate.

Contents
  load_zeros4()          offsets of the window (sorted, 10 000 values)
  calL_window(off)       log(T/2pi) at the middle of the window (mpmath, 40 digits)
  Window                 zero side C_{L,H}(t) on a grid (same algorithm as block_scan.Block)
  sigma2(alpha, y)       variance constant sigma^2 of Remark 16.3, eq. (sigma): 2 int_0^1 v (1-v)^2 sech^2(alpha y v) dv
  alpha_needed(...)      smallest alpha of a grid with max C < 2 for that alpha and all larger ones
"""
import gzip
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import psc15                       # noqa: E402
import block_scan as bs            # noqa: E402

B21 = 144176897509546973000        # zeros4: ordinates are B21 + offset
MARGIN = 60.0                      # distance kept from the ends of the window
DT = 0.005                         # grid step in t


def load_zeros4():
    path = os.path.join(psc15.DATA, "zeros4.gz")
    off = []
    with gzip.open(path, "rt") as f:
        for line in f:
            s = line.strip()
            try:
                v = float(s)
            except ValueError:
                continue
            if v > 100.0:              # the header of the file contains small integers only
                off.append(v)
    off = np.array(off)
    assert len(off) == 10000 and np.all(np.diff(off) > 0), "unexpected content of zeros4"
    return off


def calL_window(off):
    import mpmath as mp
    mp.mp.dps = 40
    mid = B21 + mp.mpf(0.5 * (off[0] + off[-1]))
    return float(mp.log(mid / (2 * mp.pi)))


class Window(bs.Block):
    """A block of zeros given by offsets; C_{L,H} is computed exactly as in block_scan.Block.
    The FFT period is at least pad * span, so that the periodic images of the window change
    C by less than 1e-6 (for the short window of 10^4 zeros the default period of
    block_scan.Block would let them in)."""

    def __init__(self, off, calL, name="Z21", margin=MARGIN, dt=DT, pad=14.0):
        self.name, self.Z = name, off
        self.T0, self.T1 = 0.0, float(off[-1] - off[0])
        self.calL = calL
        span = self.T1
        self.dt = dt
        self.nfft = 1 << int(math.ceil(math.log2(max(span + 4 * margin, pad * span) / dt)))
        self.P = self.nfft * dt
        self.dx = 2 * math.pi / self.P
        self.zr = off - off[0]
        self.k0 = int(math.ceil(margin / dt))
        self.k1 = int(math.floor((span - margin) / dt))
        self.tg = self.k0 * dt + dt * np.arange(self.k1 - self.k0 + 1)
        self.S = None


def load_window():
    off = load_zeros4()
    calL = calL_window(off)
    return off, calL, Window(off, calL)


def sigma2(alpha, y, n=20001):
    """2 int_0^1 v (1-v)^2 sech^2(alpha*y*v) dv (Simpson)."""
    v = np.linspace(0.0, 1.0, n)
    f = v * (1 - v) ** 2 / np.cosh(alpha * y * v) ** 2
    w = np.ones(n)
    w[1:-1:2] = 4
    w[2:-1:2] = 2
    return float(2 * (v[1] - v[0]) / 3 * np.dot(w, f))


def first_ok(ok, grid):
    """smallest grid value such that ok holds for it and for every larger grid value (nan if none)."""
    bad = np.flatnonzero(~np.asarray(ok))
    if not len(bad):
        return float(grid[0])
    return float(grid[bad[-1] + 1]) if bad[-1] + 1 < len(grid) else float("nan")


def diag_sum(L, H, n_exact=20_000_000):
    """D(L, H) = sum_{n < e^L} a_n(H)^2,  a_n(H) = Lambda(n) n^{-1/2} (1 - log n / L) sech(H log n).

    Exact over the prime powers n <= min(e^L, n_exact); beyond n_exact the sum over prime powers is
    replaced by its prime-number-theorem value int u w(u) du, w(u) = (1 - u/L)^2 sech^2(H u), whose
    relative error there is far below the statistical errors it is compared with (the integrand is
    exponentially small for H log n_exact >= 1).  Returns (D, D_tail) with D_tail the integral part."""
    X = math.exp(L)
    nmax = int(min(X, n_exact))
    ns, lps, _ = psc15.prime_powers(nmax)
    ns = np.asarray(ns, dtype=float)
    x = np.log(ns)
    a = np.asarray(lps) / np.sqrt(ns) * np.clip(1.0 - x / L, 0.0, None) / np.cosh(H * x)
    D = float(np.sum(a * a))
    tail = 0.0
    if X > n_exact:
        u = np.linspace(math.log(n_exact), L, 200001)
        f = u * (1 - u / L) ** 2 / np.cosh(H * u) ** 2
        tail = float(np.sum((f[1:] + f[:-1]) / 2 * np.diff(u)))
    return D + tail, tail


def var_theorem(alpha, calL, y):
    """Variance 2 D(L, H) / L^2 of the count C_{L,H} given by Theorem 16.1(ii) and (var), with L = alpha*calL, H = y/calL."""
    L = alpha * calL
    D, _ = diag_sum(L, y / calL)
    return 2.0 * D / L ** 2
