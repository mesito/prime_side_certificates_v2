"""height21_prime.py ALPHA PART NPARTS -- prime side of Theorem 13.2 over Odlyzko's window at 1.44e20.

    S_{L,H}(t) = sum_{n < e^L} a_n(H) cos(t log n),   L*C_{L,H}(t) = log(t/2pi) - 2 S_{L,H}(t) + O(1/t),

for t = Cref + d with d on the grid DD*Z, |d| <= HW (Cref = B + the integer nearest the middle of the window),
by a type-1 non-uniform FFT in d.  The phase Cref*log n is formed as g0*log n + s*log n with g0 = fl(Cref)
an exact double (reduced mod 2pi in double-word arithmetic by ddphase.py, as for the certificates at
10^21) and s = Cref - g0 an exact integer.  The prime powers n < e^L, L = ALPHA*log(Cref/2pi), are produced
by a segmented sieve; the segments are split between NPARTS processes (run PART = 0 .. NPARTS-1).
Also accumulated: sum_n a_n(H) and sum_n a_n(H)^2 (the sums S and A_2 of Theorem 16.1).

Output: results/height21_prime_a{ALPHA}_part{PART}of{NPARTS}.npz
"""
import json
import os
import sys
import time

import finufft
import mpmath as mp
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ddphase import dd_add, dd_div_d, dd_mul_d, log1p_dd, reduce_2pi   # noqa: E402
import height21 as h21                                                 # noqa: E402
from height21 import psc15                                             # noqa: E402

ALPHA, PART, NPARTS = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
DD, HW = 0.02, 700.0
HS = [0.5, 0.4, 0.3, 0.2, 0.1, 0.05]

off = h21.load_zeros4()
Cref = h21.B21 + int(round(0.5 * (off[0] + off[-1])))
g0d = float(Cref)
g0i = int(g0d)
s_shift = Cref - g0i
mp.mp.dps = 50
Lc = float(mp.log(mp.mpf(Cref) / (2 * mp.pi)))
Lmax = ALPHA * Lc
N = int(mp.floor(mp.e ** Lmax))
nmodes = int(2 * HW / DD) + 1
nmodes += (nmodes + 1) % 2
print(json.dumps(dict(Cref_minus_B=Cref - h21.B21, g0=g0i, s_shift=s_shift, Lc=Lc, L=Lmax, N=N,
                      nmodes=nmodes, H=HS, part=PART, nparts=NPARTS)), flush=True)
TWOPI = mp.mpf(2) * mp.pi
g0m = mp.mpf(g0i)


def phase(n, r=5e-4):
    """g0*log n mod 2pi for sorted exact-integer doubles n."""
    out = np.empty_like(n)
    i, M = 0, len(n)
    while i < M:
        n0 = n[i]
        j = int(np.searchsorted(n, n0 * (1 + r), side="right"))
        seg = n[i:j]
        th0 = float(mp.fmod(g0m * mp.log(mp.mpf(int(n0))), TWOPI))
        xh, xl = dd_div_d(seg - n0, np.zeros_like(seg), n0)
        lh, ll = log1p_dd(xh, xl)
        ph, pl = dd_mul_d(lh, ll, g0d)
        ph, pl = dd_add(ph, pl, np.full_like(ph, th0), np.zeros_like(ph))
        out[i:j] = reduce_2pi(ph, pl)
        i = j
    return out


F = np.zeros((len(HS), nmodes), dtype=complex)
s1 = np.zeros(len(HS))
s2 = np.zeros(len(HS))
cnt = 0


def push(n, lam):
    global F, cnt
    x = np.log(n)
    base = lam / np.sqrt(n) * np.clip(1.0 - x / Lmax, 0.0, None)
    e = np.exp(1j * (phase(n) + float(s_shift) * x))
    A = np.empty((len(HS), len(n)), dtype=complex)
    for i, H in enumerate(HS):
        a = base / np.cosh(H * x)
        A[i] = a * e
        s1[i] += float(a.sum())
        s2[i] += float((a * a).sum())
    F += finufft.nufft1d1(DD * x, A, (nmodes,), eps=1e-11, isign=1)
    cnt += len(n)


t0 = time.time()
R = int(N ** 0.5) + 1
base_primes = psc15.primes_upto(R)
if PART == 0:
    pp = []
    for p in base_primes:
        q = int(p) * int(p)
        while q <= N:
            pp.append((q, np.log(p)))
            q *= int(p)
    pp = np.array(sorted(pp))
    push(pp[:, 0].astype(float), pp[:, 1])
    print("prime powers with k >= 2:", len(pp), flush=True)
SEG = 1 << 26
lo, k = 2, 0
while lo <= N:
    hi = min(lo + SEG, N + 1)
    if k % NPARTS == PART:
        seg = np.ones(hi - lo, dtype=bool)
        for p in base_primes:
            if p * p >= hi:
                break
            st = max(p * p, ((lo + p - 1) // p) * p)
            seg[st - lo::p] = False
        pr = (np.flatnonzero(seg) + lo).astype(float)
        push(pr, np.log(pr))
        if (k // NPARTS) % 10 == 0:
            print(f"  segment {k}: terms {cnt}, {time.time() - t0:.0f} s", flush=True)
    lo = hi
    k += 1
d = (np.arange(nmodes) - nmodes // 2) * DD
np.savez(os.path.join(psc15.RESULTS, f"height21_prime_a{ALPHA:.3f}_part{PART}of{NPARTS}.npz"), d=d, F=F,
         H=np.array(HS), Cref_minus_B=Cref - h21.B21, Lc=Lc, L=Lmax, N=N, s1=s1, s2=s2, cnt=cnt,
         g0=float(g0i), s_shift=s_shift, seconds=time.time() - t0)
print("DONE", dict(terms=cnt, seconds=round(time.time() - t0, 1)), flush=True)
