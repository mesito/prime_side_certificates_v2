"""cert21_binning.py -- the bins of the moments are the exact bins j(n) = round(log n / Delta), Delta = 2^-13 (Arb).

Proposition 17.3 defines M_{j,k} with the bin j(n) := the integer nearest to log n / Delta.  The programs assign n to the
bin round(x / Delta) of a computed value x of log n:
  cert21_moments.c (primes 2^20 <= p < X):  x = fl(lbh + fl(lbl + l1)), |x - log p| <= 1.8e-15 for x < 32
      (lbh + lbl = log B_s as a double-word, |l1 - log(1 + k/B_s)| <= 1e-18, final rounding <= u*16 = 1.78e-15);
  cert21_lib.small_moments (primes < 2^20, prime powers p^m <= X, m >= 2): x = float(mid(log n)), same bound;
  in both, x * 8192 is exact, and fl(x * 8192 + 1/2) has a rounding error of at most half a unit in its last place,
  i.e. at most 2^-49 * 8192 (x * 8192 < 2^18), which is 1.78e-15 in units of x.
So the two can differ only for an n with |log n - (j + 1/2) Delta| <= 3.6e-15 for some j.  This script checks, in
Arb, every boundary (j + 1/2) Delta with 2 <= e^{(j+1/2) Delta} <= X: it lists every integer n with
|log n - (j + 1/2) Delta| <= ETA := 4e-15 (only the integer nearest to e^{(j+1/2) Delta} can qualify, since
X * ETA < 1/2), tests which of them are prime powers, and for these recomputes the bin exactly as the program which
summed them did (double arithmetic replicated operation by operation; the segment constants as in cert21_segments.py)
and compares it with the exact bin.  Output: binning.json.
"""
import json
import math
import os
import sys
import time

import flint
from flint import arb, ctx

HERE = os.path.dirname(os.path.abspath(__file__))
P0 = 1 << 20
X_FULL, X_EXT = 420_000_000_000, 1_100_000_000_000
ETA = 4e-15
DXINV = 8192.0


def segments(P, X):                      # as in cert21_segments.py
    B = P
    out = []
    while B < X:
        S = 1 << 22
        while S > B // 1024:
            S >>= 1
        out.append((B, S))
        B += S
    return out


def to_dd(x):                            # as in cert21_segments.py
    m = x.mid()
    hi = float(m)
    lo = float((m - arb(hi)).mid())
    return hi, lo


def exact_bin(n):
    ctx.prec = 300
    v = arb(n).log() * 8192 + arb(1) / 2
    f = v.floor()
    assert f.rad() == 0 or f.lower() == f.upper(), "ball straddles an integer"
    return int(f.mid().unique_fmpz())


def dhat(n, j):
    ctx.prec = 300
    return (arb(n).log() - arb(j) / 8192) * 16384


def c_bin(p, segs_full, segs_ext):
    """the bin cert21_moments.c gives to the prime p (replicated operation by operation in IEEE double)."""
    for segs in (segs_full, segs_ext):
        lo, hi = 0, len(segs) - 1
        if not (segs[0][0] <= p < segs[-1][0] + segs[-1][1]):
            continue
        while lo < hi:                                       # last segment with B <= p
            mid = (lo + hi + 1) // 2
            if segs[mid][0] <= p:
                lo = mid
            else:
                hi = mid - 1
        B, S = segs[lo]
        assert B <= p < B + S
        ctx.prec = 400
        lbh, lbl = to_dd(arb(B).log())
        k = p - B
        kd = float(k)
        Bd = float(B)
        d1 = kd / Bd
        l1 = d1 * (1.0 - d1 * (0.5 - d1 * (1.0 / 3 - d1 * (0.25 - d1 * (0.2 - d1 * (1.0 / 6))))))
        x = lbh + (lbl + l1)
        return int(math.floor(x * DXINV + 0.5)), x
    raise ValueError("p outside the segments")


def arb_bin(n):
    """the bin cert21_lib.small_moments gives to n."""
    ctx.prec = 300
    x = arb(n).log()
    return int(math.floor(float(x.mid()) * 8192 + 0.5))


def main():
    t = time.time()
    ctx.prec = 160
    jmax = int(math.floor(math.log(X_EXT) * 8192)) + 1
    cand = []
    nb = 0
    for j in range(jmax + 1):
        b = arb(2 * j + 1) / 16384
        E = b.exp()
        if float(E.upper()) < 2.0:
            continue
        if float(E.lower()) > X_EXT:
            break
        nb += 1
        n0 = int(E.mid().floor().unique_fmpz())
        for n in (n0, n0 + 1):
            d = abs(arb(n).log() - b)
            if float(d.lower()) <= ETA:
                cand.append((j, n, float(d.mid())))
    segs_full = segments(P0, X_FULL)
    Bl, Sl = segs_full[-1]
    segs_ext = segments(Bl + Sl, X_EXT)
    rows = []
    for (j, n, d) in cand:
        z = flint.fmpz(n)
        if z.is_prime():
            kind = "prime, cert21_moments.c" if P0 <= n < X_EXT else "prime, small_moments (Arb)"
            p, m = n, 1
        else:
            pp = None
            for m in range(2, 41):
                r = z.root(m)
                if r ** m == z and r.is_prime():
                    pp = (int(r), m)
                    break
            if pp is None:
                rows.append(dict(j=j, n=n, dist=d, prime_power=False))
                continue
            p, m = pp
            kind = f"prime power p^{m}, small_moments (Arb)"
        ex = exact_bin(n)
        if kind.startswith("prime, cert21"):
            ab, x = c_bin(n, segs_full, segs_ext)
        else:
            ab = arb_bin(n)
        dh = dhat(n, ab)
        rows.append(dict(j=j, n=n, dist=d, prime_power=True, kind=kind, exact_bin=ex, program_bin=ab,
                         same=(ex == ab), dhat_program=float(dh.mid()), abs_dhat_le_1=bool(float(abs(dh).upper()) <= 1)))
    out = dict(eta=ETA, X=X_EXT, boundaries_checked=nb, integers_within_eta=len(cand),
               prime_powers_within_eta=sum(1 for r in rows if r["prime_power"]),
               all_program_bins_exact=all(r["same"] for r in rows if r["prime_power"]),
               rows=rows, seconds=time.time() - t)
    with open(os.path.join(HERE, "binning.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}))
    for r in rows:
        print(r)


if __name__ == "__main__":
    sys.exit(main())
