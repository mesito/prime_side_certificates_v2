"""ladder_certify.py -- the unconditional ladder of Theorem 14.2, planned in double
precision and certified in Arb ball arithmetic.

Claim certified on success (for the chosen zero-counting constants):
    zeta has no zeros with |beta - 1/2| >= h_J = 0.1 and 0 < gamma <= E_J,
from the prime powers n <= e^L only.  No zero of zeta and no value of zeta is used.

Steps
  1. plan  (float): prime sums on the grid t = 14 + k/50 by a type-1 NUFFT, ends E_i of
     the levels, greedy choice of nodes.  Nothing of the plan is trusted.
  2. certify (Arb): for every node and level an upper bound C_up >= C_{L,h_{i-1}}(t_j)
     from Theorem 13.2; far-zero bound of Lemma 14.1; widths w_j from (F3) of Lemma 13.3;
     exact (rational) check that the intervals [t_j - w_j, t_j + w_j] cover [14, E_i].

Usage:  python ladder_certify.py [--counting bw|ismail] [--Tb 10200] [--L 11] [--procs 2]
Output: results/ladder_L{L}_{counting}.json, results/ladder_L{L}_{counting}_nodes.npz
"""
import argparse
import math
import multiprocessing as mp
import time
from fractions import Fraction

import numpy as np
from flint import arb, arb_mat, ctx

import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import psc15

ctx.prec = 80
T_START = 14          # no zeros with 0 < gamma < 14
GRID = 50             # nodes are k/GRID
S_MIN = 0.03          # planning slack
W_DEN = 10 ** 7       # widths are rounded down to multiples of 1/W_DEN


def up(x):
    return math.nextafter(float(arb(x).upper()), math.inf)


def dn(x):
    return math.nextafter(float(arb(x).lower()), -math.inf)


# ------------------------------------------------------------------ far-zero bound (Lemma 14.1)
def far_brace_float(t, Tp, ABC):
    A, B, C = ABC
    D = Tp - t
    E = A * math.log(Tp) + B * math.log(math.log(Tp)) + C
    return ((np.log(t / (2 * math.pi)) / D + np.log1p(D / t) / D + np.log1p(t / D) / t) / (2 * math.pi)
            + 2 * E / D ** 2 + (A + B) / (Tp * D)
            + (math.log(Tp / (2 * math.pi)) + 1) / (2 * math.pi * Tp) + (2 * E + A + B) / Tp ** 2)


def far_brace_arb(t, Tp, ABC):
    A, B, C = ABC
    D = Tp - t
    twopi = 2 * arb.pi()
    E = A * Tp.log() + B * Tp.log().log() + C
    return (((t / twopi).log() / D + (1 + D / t).log() / D + (1 + t / D).log() / t) / twopi
            + 2 * E / (D * D) + (A + B) / (Tp * D)
            + ((Tp / twopi).log() + 1) / (twopi * Tp) + (2 * E + A + B) / (Tp * Tp))


# ------------------------------------------------------------------ Arb worker
_W = {}


def _init(L, levels_m):
    ctx.prec = 80
    ns, lps, _ = psc15.prime_powers(math.exp(L))
    Lb = arb(L)
    logs = [arb(int(n)).log() for n in ns]
    # Lambda(n) = log p, exactly, from the prime p of n = p^k
    lam = []
    for n in ns:
        n = int(n)
        p = n
        for q in range(2, int(n ** 0.5) + 2):
            if n % q == 0:
                p = q
                break
        lam.append(arb(p).log())
    sq = [arb(int(n)).sqrt() for n in ns]
    rows = []
    for m in levels_m:
        H = arb(m) / 1000
        rows.append([lm / s_ * (1 - lg / Lb) / (H * lg).cosh() for lm, s_, lg in zip(lam, sq, logs)])
    _W["A"] = arb_mat(len(levels_m), len(ns), [a for row in rows for a in row])
    _W["logs"] = logs
    _W["L"] = Lb


def _work(args):
    ks, EA, Vh = args
    A, logs, Lb = _W["A"], _W["logs"], _W["L"]
    twopi = 2 * arb.pi()
    out = np.empty((len(ks), len(EA)))
    mid = np.empty((len(ks), len(EA)))
    for r, k in enumerate(ks):
        t = arb(int(k)) / GRID
        col = arb_mat(len(logs), 1, [(t * lg).cos() for lg in logs])
        P = A * col
        base = (t / twopi).log()
        for i in range(len(EA)):
            c = (base + arb(EA[i]) / t + 4 * arb(Vh[i]) / (t * t)) / Lb - 2 * P[i, 0] / Lb
            out[r, i] = up(c)
            mid[r, i] = float(c.mid())
    return ks, out, mid


# ------------------------------------------------------------------ plan (float)
def plan(L, Tb, consts, ABC, levels_m):
    ns, lps, nprimes = psc15.prime_powers(math.exp(L))
    K = int(round((Tb - T_START) * GRID))
    tg = T_START + np.arange(K + 1) / GRID
    J = len(levels_m) - 1
    Cp = np.empty((J, K + 1))
    for i in range(J):
        H = levels_m[i] / 1000
        cst = consts["levels"][str(levels_m[i])]
        P = psc15.prime_sum_grid(T_START, 1.0 / GRID, K, L, H, ns, lps)
        Cp[i] = (np.log(tg / (2 * np.pi)) + cst["E_A"] / tg + 4 * cst["V_half"] / tg ** 2) / L - 2 * P / L
    ends = []          # grid index of E_i, i = 1..J
    slack = np.empty((J, K + 1))
    prev = None
    for i in range(J):
        eta = (levels_m[i] - levels_m[i + 1]) / 1000
        cost = 2.0 / 3.0 * eta * L
        if i == 0:
            far = np.zeros(K + 1)
            kmax = K
        else:
            Tp = T_START + prev / GRID
            Vs = consts["levels"][str(levels_m[i])]["V_sup"]
            far = np.full(K + 1, np.inf)
            idx = np.arange(prev)                    # t < E_{i-1}
            far[idx] = 2 * Vs / L * far_brace_float(tg[idx], Tp, ABC)
            kmax = prev - 1
        s = 2 - cost - far - Cp[i]
        slack[i] = s
        bad = np.flatnonzero(s[:kmax + 1] < S_MIN)
        # the end: last grid point below which the planning slack holds on a final stretch;
        # isolated interior failures (none occur) would be reported by the certification
        e = kmax
        while e > 0 and s[e] < S_MIN:
            e -= 1
        # walk left over the region next to the previous end where the far term dominates
        while True:
            b = bad[bad <= e]
            if len(b) == 0 or b[-1] < e - 50 * GRID:
                break
            e = b[-1] - 1
            while e > 0 and s[e] < S_MIN:
                e -= 1
        ends.append(e)
        prev = e
    # widths for planning
    wmax = math.pi / (2 * L)
    wl = np.minimum(wmax, np.sqrt(6 * np.clip(slack, 0, None)) / L) * 0.97
    nodes = []
    frontier = 0.0                       # in units of t - T_START
    seg_ends = ends[::-1]                # increasing: E_J <= ... <= E_1
    for sidx, e in enumerate(seg_ends):
        nact = J - sidx                  # number of active levels on this segment
        w = wl[:nact].min(axis=0)
        te = e / GRID
        while frontier < te - w[e]:
            # among the grid nodes k <= e with t - w <= frontier take the one maximising t + w
            lo = int(math.floor(frontier * GRID))
            reach = int(wmax * GRID) + 2
            cand = np.arange(max(0, lo - reach), min(e, lo + reach) + 1)
            ok = cand / GRID - w[cand] <= frontier
            c = cand[ok]
            best = c[np.argmax(c / GRID + w[c])] if len(c) else -1
            if best < 0 or best / GRID + w[best] <= frontier:
                raise RuntimeError(f"planning gap at t = {T_START + frontier:.4f}, segment {sidx}")
            nodes.append(int(best))
            frontier = best / GRID + w[best]
        nodes.append(int(e))             # forced end node
        frontier = max(frontier, te)
    nodes = np.unique(np.array(nodes, dtype=np.int64))
    return dict(tg=tg, Cp=Cp, ends=ends, nodes=nodes, nprimes=nprimes, npowers=len(ns), nmax=int(ns[-1]))


# ------------------------------------------------------------------ certification
def certify(L, pl, consts, ABCs, levels_m, CUP):
    """exact check of the hypotheses of Theorem 14.2. Returns per-level report or raises."""
    J = len(levels_m) - 1
    Lb = arb(L)
    ABC = tuple(arb(s) for s in ABCs)
    nodes = pl["nodes"]
    rep = []
    wmax = Fraction(int(dn(arb.pi() / (2 * Lb)) * W_DEN) - 1, W_DEN)
    for i in range(J):
        e = pl["ends"][i]
        H = arb(levels_m[i]) / 1000
        eta = arb(levels_m[i] - levels_m[i + 1]) / 1000
        cost = arb(2) / 3 * eta * Lb
        sel = nodes[nodes <= e]
        Tp = None if i == 0 else arb(T_START) + arb(int(pl["ends"][i - 1])) / GRID
        Vs = arb(consts["levels"][str(levels_m[i])]["V_sup"])
        cover = Fraction(T_START)            # covered up to here
        smin, cmax, fmax = math.inf, 0.0, 0.0
        first = True
        for k in sel:
            t = arb(T_START) + arb(int(k)) / GRID
            far = arb(0) if i == 0 else 2 * Vs / Lb * far_brace_arb(t, Tp, ABC)
            cu = CUP[int(k)][i]
            s = 2 - cost - far - arb(cu)
            sl = dn(s)
            if not sl > 0:
                raise RuntimeError(f"level {i+1}: no slack at node t = {T_START + k / GRID}")
            w = min(wmax, Fraction(int(dn((6 * arb(sl)).sqrt() / Lb) * W_DEN) - 1, W_DEN))
            tq = Fraction(T_START) + Fraction(int(k), GRID)
            if tq - w > cover:
                raise RuntimeError(f"level {i+1}: gap before node t = {float(tq)} (covered to {float(cover)})")
            cover = max(cover, tq + w)
            if k < e - 50 * GRID:
                smin = min(smin, sl)
            cmax = max(cmax, cu)
            fmax = max(fmax, up(far))
        Eq = Fraction(T_START) + Fraction(int(e), GRID)
        if cover < Eq:
            raise RuntimeError(f"level {i+1}: cover ends at {float(cover)} < E = {float(Eq)}")
        rep.append(dict(level=i + 1, H=levels_m[i] / 1000, h_next=levels_m[i + 1] / 1000, end=float(Eq),
                        nodes=int(len(sel)), max_Cup=cmax, min_slack_interior=smin, max_far=fmax))
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--counting", default="bw", choices=list(psc15.COUNTING))
    ap.add_argument("--Tb", type=float, default=10200.0)
    ap.add_argument("--L", type=int, default=11)
    ap.add_argument("--procs", type=int, default=2)
    a = ap.parse_args()
    L, levels_m = a.L, psc15.LEVELS_M
    consts = psc15.load_json(f"ladder_constants_L{L}.json")
    ABCs = psc15.COUNTING[a.counting]
    ABCf = tuple(float(s) for s in ABCs)
    t0 = time.time()
    pl = plan(L, a.Tb, consts, ABCf, levels_m)
    t_plan = time.time() - t0
    nodes = pl["nodes"]
    print(f"plan: {len(nodes)} nodes, ends {[round(T_START + e / GRID, 2) for e in pl['ends']]}  ({t_plan:.1f} s)", flush=True)
    kl = [m for m in levels_m[:-1]]
    EA = [consts["levels"][str(m)]["E_A"] for m in kl]
    Vh = [consts["levels"][str(m)]["V_half"] for m in kl]
    # absolute node index k_abs = T_START*GRID + k so that t = k_abs/GRID exactly
    kabs = nodes + T_START * GRID
    chunks = [(kabs[i:i + 64], EA, Vh) for i in range(0, len(kabs), 64)]
    t1 = time.time()
    CUP, MID = {}, {}
    with mp.Pool(a.procs, initializer=_init, initargs=(L, kl)) as pool:
        for n, (ks, out, mid) in enumerate(pool.imap_unordered(_work, chunks)):
            for r, k in enumerate(ks):
                CUP[int(k) - T_START * GRID] = out[r]
                MID[int(k) - T_START * GRID] = mid[r]
            if n % 100 == 0:
                print(f"  arb: {n * 64}/{len(kabs)} nodes, {time.time() - t1:.0f} s", flush=True)
    t_arb = time.time() - t1
    t2 = time.time()
    rep = certify(L, pl, consts, ABCs, levels_m, CUP)
    t_cert = time.time() - t2
    # float pilot against Arb midpoints
    dmax = max(float(np.max(np.abs(MID[int(k)] - pl["Cp"][:, int(k)]))) for k in nodes)
    final_end = rep[-1]["end"]
    res = dict(L=L, X=math.exp(L), counting=a.counting, ABC=list(ABCs), Tb=a.Tb, T_start=T_START,
               levels=[m / 1000 for m in levels_m], ends=[r["end"] for r in rep], final_end=final_end,
               buffer=a.Tb - final_end, n_nodes=int(len(nodes)), nodes_per_unit=len(nodes) / (a.Tb - T_START),
               n_primes=pl["nprimes"], n_prime_powers=pl["npowers"], largest_prime_power=pl["nmax"],
               per_level=rep, pilot_vs_arb_maxdiff=dmax, prec_bits=ctx.prec,
               seconds=dict(plan=round(t_plan, 1), arb=round(t_arb, 1), certify=round(t_cert, 1)),
               certified=True)
    tag = f"ladder_L{L}_{a.counting}"
    psc15.save_json(tag + ".json", res)
    np.savez_compressed(psc15.RESULTS + f"/{tag}_nodes.npz", k=nodes,
                        Cup=np.array([CUP[int(k)] for k in nodes]), ends=np.array(pl["ends"]))
    print(f"CERTIFIED: no zeros with |beta-1/2| >= {levels_m[-1]/1000} and 0 < gamma <= {final_end}"
          f"  (counting = {a.counting}; {len(nodes)} nodes; arb {t_arb:.0f} s)")
    for r in rep:
        print(f"  level {r['level']:2d}  H={r['H']:.3f} -> {r['h_next']:.3f}  E={r['end']:.2f}  nodes={r['nodes']}"
              f"  max C_up={r['max_Cup']:.4f}  min slack={r['min_slack_interior']:.4f}")


if __name__ == "__main__":
    main()
