"""psc15.py -- shared definitions for the v15 additions to
"Prime-side certificates against off-line zeros of the Riemann zeta function".

Notation of the paper (Sections 12-15):
    k_H(x)   = (1 - |x|/L)_+ sech(H x)                      box-autocorrelation kernel at level H
    K^_H(v)  = int k_H(x) e^{ivx} dx
    C_{L,H}(t) = (1/L) sum_rho K^_H(gamma_rho - t)          zero side (all non-trivial zeros)
               = Main_{L,H}(t)/L - (2/L) sum_{n<=e^L} a_n(H) cos(t log n)      prime side
    a_n(H)   = Lambda(n) n^{-1/2} (1 - log n/L) sech(H log n)

Everything in this module is double precision ("float"); the rigorous parts are
in ladder_constants.py and ladder_certify.py (Arb ball arithmetic).
"""
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
DATA = os.environ.get("PSC15_DATA", os.path.join(HERE, "data"))
os.makedirs(RESULTS, exist_ok=True)

# zero-counting constants |N(T) - (T/2pi) log(T/2pi e)| <= A log T + B log log T + C  (T >= e)
COUNTING = {
    "bw": ("0.10076", "0.24460", "8.08344"),         # Bellotti-Wong (Section 4 of the paper)
    "ismail": ("0.134791", "0.159606", "2.380817"),  # Ismail, S(T) at finite heights, Cor. 1.4
}

# depths of the ladder in thousandths (h_0 = 1/2 > h_1 > ... > h_J = 0.1)
LEVELS_M = [500, 450, 400, 350, 310, 280, 250, 230, 210, 190, 175, 160, 150, 140, 130, 120, 113, 106, 100]


def save_json(name, obj):
    path = os.path.join(RESULTS, name)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True)
    return path


def load_json(name):
    with open(os.path.join(RESULTS, name)) as f:
        return json.load(f)


# ---------------------------------------------------------------- primes
def primes_upto(n):
    n = int(n)
    s = np.ones(n + 1, dtype=bool)
    s[:2] = False
    for i in range(2, int(n ** 0.5) + 1):
        if s[i]:
            s[i * i::i] = False
    return np.flatnonzero(s)


def prime_powers(xmax):
    """prime powers n = p^k <= xmax: arrays (n, log p), sorted by n."""
    xmax = int(math.floor(xmax))
    ps = primes_upto(xmax)
    ns, lps = [], []
    for p in ps:
        p = int(p)
        q = p
        lp = math.log(p)
        while q <= xmax:
            ns.append(q)
            lps.append(lp)
            q *= p
    ns = np.array(ns, dtype=np.int64)
    lps = np.array(lps)
    o = np.argsort(ns)
    return ns[o], lps[o], len(ps)


def coeffs(L, H, ns, lps):
    """a_n(H) = Lambda(n) n^{-1/2} (1 - log n/L) sech(H log n) for the prime powers ns."""
    ln = np.log(ns.astype(float))
    return lps / np.sqrt(ns) * np.clip(1.0 - ln / L, 0.0, None) / np.cosh(H * ln), ln


# ---------------------------------------------------------------- kernel (float)
_GL = {}


def gl(n, a, b):
    if n not in _GL:
        _GL[n] = np.polynomial.legendre.leggauss(n)
    x, w = _GL[n]
    return 0.5 * (b - a) * x + 0.5 * (b + a), 0.5 * (b - a) * w


def gl_panels(a, b, panels, order=20):
    """composite Gauss-Legendre nodes and weights on [a,b]."""
    edges = np.linspace(a, b, panels + 1)
    x0, w0 = np.polynomial.legendre.leggauss(order)
    h = (edges[1:] - edges[:-1]) / 2
    m = (edges[1:] + edges[:-1]) / 2
    return (m[:, None] + h[:, None] * x0[None, :]).ravel(), (h[:, None] * w0[None, :]).ravel()


def kH(x, L, H):
    return np.clip(1 - np.abs(x) / L, 0, None) / np.cosh(H * x)


def Khat(v, L, H, y=0.0, panels=None):
    """(1/2)[K^_H(v - iy) + K^_H(v + iy)] = 2 int_0^L (1-x/L) cosh(yx)/cosh(Hx) cos(vx) dx  (real v)."""
    v = np.atleast_1d(np.asarray(v, float))
    if panels is None:
        panels = int(8 + (np.max(np.abs(v)) * L) / 4)
    x, w = gl_panels(0.0, L, panels)
    f = (1 - x / L) * np.cosh(y * x) / np.cosh(H * x) * w
    out = np.empty(v.shape)
    step = max(1, int(4e6 // len(x)))
    for i in range(0, len(v), step):
        out[i:i + step] = 2 * np.cos(np.outer(v[i:i + step], x)) @ f
    return out


def main_term(t, L, H, q=1, parity=0, pole=True, panels=4000):
    """Archimedean (+ pole) part of L*C_{L,H}(t), by quadrature of the absolutely
    convergent representation (valid for every real t):
        log(q/pi) + int_0^L [e^{-2x}/x - k_H(x) cos(tx) e^{(1/2-parity)x}/sinh x] dx + E_1(2L)
        (+ 4 int_0^L k_H(x) cosh(x/2) cos(tx) dx for zeta, q = 1, parity 0).
    """
    from scipy.special import exp1
    t = np.atleast_1d(np.asarray(t, float))
    x, w = gl_panels(0.0, L, max(panels, int(np.max(np.abs(t)) * L / 2) + 50))
    k = kH(x, L, H)
    g = np.exp((0.5 - parity) * x) / np.sinh(x)
    out = np.empty(t.shape)
    step = max(1, int(4e6 // len(x)))
    a0 = float(np.sum(w * (np.exp(-2 * x) - k * x * g) / x))          # non-oscillating part
    for i in range(0, len(t), step):
        c = np.cos(np.outer(t[i:i + step], x))
        osc = (1.0 - c) @ (w * k * g)                                     # int k g (1 - cos tx)
        val = math.log(q / math.pi) + a0 + osc + float(exp1(2 * L))
        if pole:
            val = val + 4 * (c @ (w * k * np.cosh(x / 2)))
        out[i:i + step] = val
    return out


def prime_sum_grid(t0, dt, K, L, H, ns, lps, chi=None):
    """P(t_k) = sum_n a_n(H) Re(chi(n) n^{-i t_k}),  t_k = t0 + k dt, k = 0..K   (type-1 NUFFT)."""
    import finufft
    a, ln = coeffs(L, H, ns, lps)
    c = a * np.exp(-1j * t0 * ln)
    if chi is not None:
        c = c * chi
    x = (-(dt * ln)) % (2 * np.pi)
    N = 2 * (K + 1)
    f = finufft.nufft1d1(x, c.astype(np.complex128), N, isign=1, eps=1e-10)
    return f[N // 2:N // 2 + K + 1].real


def prime_sum_direct(t, L, H, ns, lps, chi=None):
    a, ln = coeffs(L, H, ns, lps)
    t = np.atleast_1d(np.asarray(t, float))
    out = np.empty(t.shape)
    step = max(1, int(4e6 // len(ns)))
    for i in range(0, len(t), step):
        ph = np.exp(-1j * np.outer(t[i:i + step], ln))
        if chi is not None:
            ph = ph * chi[None, :]
        out[i:i + step] = ph.real @ a
    return out


# ---------------------------------------------------------------- zero data
def load_zeros6():
    """first 2 001 052 zero ordinates (Odlyzko, zeros6), packed as in the repository
    Speiser_Lehmer_identity_v2 (data/zeros6.npz)."""
    p = os.path.join(DATA, "zeros6.npz")
    if not os.path.exists(p):
        raise FileNotFoundError("zeros6.npz not found in " + DATA + "; see README_v15.md (PSC15_DATA)")
    z = np.load(p)
    d = z["delta"].astype(np.int64)
    d[z["exc_idx"]] = z["exc_val"]
    first = int(z["first"][0])
    return np.concatenate(([first], first + np.cumsum(d))) * 1e-9


def load_block(name):
    """consecutive zero ordinates of a block (float64): E2 = 772 719 zeros near 8.436e9
    (lmfdb_zeros_parsed.npy), E3 = 2 000 000 zeros near 3.061e10 (zeros_E3.npy)."""
    fn = {"E2": "lmfdb_zeros_parsed.npy", "E3": "zeros_E3.npy"}[name]
    p = os.path.join(DATA, fn)
    if not os.path.exists(p):
        raise FileNotFoundError(fn + " not found in " + DATA + "; see README_v15.md (PSC15_DATA)")
    return np.load(p).astype(np.float64)
