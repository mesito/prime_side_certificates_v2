"""cert21_segments.py -- per-segment constants for the rigorous prime moments at t0 = B21 + 1243 (B21 = 144176897509546973000).

For a segment [Bs, Bs+S) of integers (Bs even, S a power of two, S <= Bs/1024, S <= 2^22) and n = Bs + k:
  t0*log(n)/(2*pi) = t0*log(Bs)/(2*pi) + a1*k - a2*k^2 + Q(k/Bs),   a1 = t0/(2*pi*Bs), a2 = t0/(4*pi*Bs^2),
  Q(delta) = sum_{j>=3} (-1)^(j+1) t0/(2*pi*j) * delta^j.
The C program needs frac parts of t0*log(Bs)/(2pi), a1, a2 as 128-bit fixed-point fractions (F0, F1, F2), log(Bs) as a
double-double, and the number J of terms of Q.  All are computed here in Arb (python-flint) at 400 bits; every fixed-point
value is the floor of 2^128 times a point of the Arb ball, and the script checks that the radius of each ball is < 2^-140.
Output: binary file of records (little-endian): uint64 Bs, uint32 S, uint32 J, 3 x (uint64 lo, uint64 hi), double logB_hi,
double logB_lo.  Also bq.bin: the dd constants b_j = (-1)^(j+1) t0/(2 pi j), j = 3..24.
"""
import sys, struct, math
import flint
from flint import arb, ctx

ctx.prec = 400
B21 = 144176897509546973000
T0 = B21 + 1243
t0 = arb(T0)
twopi = 2 * arb.pi()
TWO128 = arb(2) ** 128
EPS_TURNS = 1e-21          # truncation target for Q (turns)


def frac_fixed(x):
    """floor(2^128 * frac(x)) for an arb x with tiny radius; returns (int, radius bound in units of 2^-128)."""
    m = x.mid(); r = x.rad()
    fl = m.floor()
    f = m - fl
    v = (f * TWO128).floor()
    vi = int(v.unique_fmpz())
    rr = float((r * TWO128).mid()) + 1.0
    assert float(r.mid()) < 2.0 ** -140 or float(r.mid()) == 0.0, ('radius too large', r)
    return vi % (1 << 128), rr


def to_dd(x):
    m = x.mid()
    hi = float(m)
    lo = float((m - arb(hi)).mid())
    return hi, lo


def J_needed(delta_max):
    j = 3
    while True:
        term = T0 / (2 * math.pi * (j + 1)) * delta_max ** (j + 1) / (1 - delta_max)
        if term < EPS_TURNS:
            return j
        j += 1


def segments(P0, X):
    B = P0
    out = []
    while B < X:
        S = 1 << 22
        while S > B // 1024:
            S >>= 1
        assert S >= 2 and B % 2 == 0
        out.append((B, S))
        B += S
    return out


def main(P0, X, out_name):
    segs = segments(P0, X)
    with open(out_name, 'wb') as fh:
        for (B, S) in segs:
            lb = arb(B).log()
            F0, r0 = frac_fixed(t0 * lb / twopi)
            F1, r1 = frac_fixed(t0 / (twopi * B))
            F2, r2 = frac_fixed(t0 / (2 * twopi * arb(B) ** 2))
            J = J_needed(S / B)
            hi, lo = to_dd(lb)
            rec = struct.pack('<QII', B, S, J)
            for F in (F0, F1, F2):
                rec += struct.pack('<QQ', F & ((1 << 64) - 1), F >> 64)
            rec += struct.pack('<dd', hi, lo)
            fh.write(rec)
    with open(out_name + '.bq', 'wb') as fh:
        for j in range(3, 25):
            b = (-1) ** (j + 1) * t0 / (twopi * j)
            fh.write(struct.pack('<dd', *to_dd(b)))
    with open(out_name + '.trig', 'wb') as fh:
        ct = [float((2 * arb.pi() * i / 1024).cos().mid()) for i in range(1024)]
        st = [float((2 * arb.pi() * i / 1024).sin().mid()) for i in range(1024)]
        fh.write(struct.pack('<1024d', *ct)); fh.write(struct.pack('<1024d', *st))
    print(len(segs), 'segments', segs[0], segs[-1])


if __name__ == '__main__':
    main(int(sys.argv[1]), int(float(sys.argv[2])), sys.argv[3])
