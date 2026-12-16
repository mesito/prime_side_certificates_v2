"""cert21_lib.py -- Arb-side pieces of the certificate at t0 = B21 + 1243 (B21 = 144176897509546973000).

twiddles()          e^{2 pi i t/N}, t < N/2, N = 2^22, rounded to nearest from Arb balls (error <= 2^-53 per component)
small_moments(X)    exact (Arb) binned moments of the primes p < 2^20 and of all prime powers p^m <= X, m >= 2
combine(files)      sum of the moment files (double-double -> double) and of the small part
ghat(L, H, jL)      ghat_a[j] = g^(a)(x_j) (DX/2)^a / a!, g = (1 - x/L) sech(H x), with a proved error bound
V_layer(L, H, y0, y1)   upper bound for sup_{y0<=y<=y1} V_H(y) (eq. (VH) of the paper), L real
"""
import math, struct, os, numpy as np
from flint import arb, acb, ctx

B21 = 144176897509546973000
T0 = B21 + 1243
DX = 1.0 / 8192
K = 15
LOGN = 22
N = 1 << LOGN
HERE = os.path.dirname(os.path.abspath(__file__))


def up(x):
    return math.nextafter(float(arb(x).upper()), math.inf)


def dn(x):
    return math.nextafter(float(arb(x).lower()), -math.inf)


def twiddles(fn):
    ctx.prec = 80
    half = N // 2
    wr = np.empty(half); wi = np.empty(half)
    for t in range(half):
        x = arb(2 * t) / N            # angle = pi * x
        wr[t] = float(x.cos_pi().mid()); wi[t] = float(x.sin_pi().mid())
    with open(fn, 'wb') as f:
        wr.tofile(f); wi.tofile(f)


def primes_upto(n):
    s = np.ones(n + 1, dtype=bool); s[:2] = False
    for q in range(2, int(n ** 0.5) + 1):
        if s[q]:
            s[q * q::q] = False
    return np.nonzero(s)[0]


def small_terms(X, P0=1 << 20):
    """(n, log p) for primes n < P0 and prime powers p^m <= X, m >= 2."""
    ps = primes_upto(int(math.isqrt(X)) + 2)
    out = [(int(p), int(p)) for p in ps if p < P0]
    out += [(int(p), int(p)) for p in primes_upto(P0) if p > ps[-1]]
    for p in ps:
        p = int(p); q = p * p
        while q <= X:
            out.append((q, p)); q *= p
    return out


def small_moments(X, NJ):
    ctx.prec = 300
    t0 = arb(T0); twopi = 2 * arb.pi()
    Mr = np.zeros((NJ, K)); Mi = np.zeros((NJ, K)); W = np.zeros(NJ)
    acc = {}
    for (n, p) in small_terms(X):
        x = arb(n).log(); w = arb(p).log() / arb(n).sqrt()
        j = int(math.floor(float(x.mid()) * 8192 + 0.5))
        ph = t0 * x / twopi; ph = ph - ph.mid().floor()
        z = w * acb(0, twopi * ph).exp()
        dh = (x - arb(j) / 8192) * 16384
        assert float(abs(dh).upper()) <= 1.0 + 1e-12
        a = acc.setdefault(j, [acb(0)] * K + [arb(0)])
        for k in range(K):
            a[k] += z; z = z * dh
        a[K] += w
    for j, a in acc.items():
        for k in range(K):
            Mr[j, k] = float(a[k].real.mid()); Mi[j, k] = float(a[k].imag.mid())
        W[j] = up(a[K])
    return Mr, Mi, W


def load_mom(fn):
    with open(fn, 'rb') as f:
        jlo, nb, k, npr = struct.unpack('<4q', f.read(32))
        a = np.fromfile(f, dtype='<f8')
    n = nb * k
    return dict(jlo=jlo, nb=nb, npr=npr, rh=a[:n].reshape(nb, k), rl=a[n:2 * n].reshape(nb, k),
                ih=a[2 * n:3 * n].reshape(nb, k), il=a[3 * n:4 * n].reshape(nb, k), W=a[4 * n:4 * n + nb])


def combine(files, small, NJ):
    """returns Mr, Mi, W (double), and per-bin error bound E[j] for every moment (same for all k):
       C accumulation (<= 4.6e-13 W, blocks of 4096 in double), phase/trig/d errors (<= 4e-13 W), dd->double and
       the final additions (<= 4u |M|)."""
    Mr, Mi, W = [a.copy() for a in small]
    E = np.zeros(NJ)
    for fn in files:
        d = load_mom(fn); j0 = d['jlo']; j1 = j0 + d['nb']
        Mr[j0:j1] += d['rh'] + d['rl']; Mi[j0:j1] += d['ih'] + d['il']; W[j0:j1] += d['W']
        E[j0:j1] += 1e-12 * d['W']
    E += 4 * 1.1102230246251565e-16 * (np.abs(Mr) + np.abs(Mi)).max(axis=1) + 1e-30
    W *= (1 + 1e-10)
    return Mr, Mi, W, E


def ghat(L, H, jL, A=4):
    """ghat[a][j] for j = 0..jL and a = 0..A, and an absolute error bound per a (same for all j).
       E_j = exp(-H x_j) = Q_hi[j >> 10] * Q_lo[j & 1023] with both factors from Arb (rel. error <= u each), so E_j has
       relative error <= 3u; sech = 2E/(1+E^2), tanh = (1-E^2)/(1+E^2); derivatives of sech by the polynomials in
       (sech, tanh) below.  Every quantity is in [-25, 25]; the absolute errors are bounded by 200u per derivative."""
    ctx.prec = 80
    Hb = arb(H)
    qlo = np.array([float((-Hb * j / 8192).exp().mid()) for j in range(1024)])
    nhi = (jL >> 10) + 1
    qhi = np.array([float((-Hb * (1024 * a) / 8192).exp().mid()) for a in range(nhi)])
    j = np.arange(jL + 1)
    E = qhi[j >> 10] * qlo[j & 1023]
    E2 = E * E
    s = 2 * E / (1 + E2); th = (1 - E2) / (1 + E2)
    s2 = s * s
    sd = [s, -th * s, s * (1 - 2 * s2), -th * s * (1 - 6 * s2), s * (1 - 20 * s2 + 24 * s2 * s2)]
    x = j * DX
    lin = 1 - x / L
    gh = np.empty((A + 1, jL + 1)); errs = []
    h = DX / 2
    for a in range(A + 1):
        ga = lin * H ** a * sd[a] - (a / L) * H ** (a - 1) * sd[a - 1] if a > 0 else lin * sd[0]
        gh[a] = ga * h ** a / math.factorial(a)
        errs.append(200 * 1.1102230246251565e-16 * 25 * h ** a / math.factorial(a))
    return gh, errs


def V_layer(L, H, y0, y1, cells=128, minus=False):
    """upper bound of V_H(y) = (1+omega(L))/L + int_0^L |W''|, sup over y in [y0, y1] (y as one ball).
    minus=True: V^-_H(y) = (omega(L)-1)/L + int_0^L |W''| = V_H(y) - 2/L (the bound of the negative part, y >= H)."""
    ctx.prec = 80
    y = arb(y0).union(arb(y1)); Hb = arb(H); Lb = arb(L)
    R = (y * Lb).cosh() / (Hb * Lb).cosh()
    n = int(math.ceil(L * cells))
    tot = 0.0
    for k in range(n):
        a = arb(k) / cells; b = arb(min((k + 1) / cells, L))
        x = a.union(b)
        th = (Hb * x).tanh(); ty = (y * x).tanh(); om = (y * x).cosh() / (Hb * x).cosh()
        d1 = y * ty - Hb * th
        w2 = (1 - x / Lb) * om * (y * y - Hb * Hb - 2 * Hb * th * d1) - (2 / Lb) * om * d1
        tot += up(abs(w2)) * float((b - a).upper())
    if minus:
        assert float(arb(y0).lower()) >= float(Hb.upper()) - 1e-300
        return up((R - 1) / Lb) + tot * (1 + 1e-12)
    return up((1 + R) / Lb) + tot * (1 + 1e-12)
