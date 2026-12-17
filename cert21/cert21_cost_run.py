"""cert21_cost_run.py -- Table 24: the price of the one-line criterion on the interior of Odlyzko's window at
1.44e20, from the primes: for each depth h one cutoff at which the criterion provably fails and one at which it
provably holds (class Cost of cert21_cost.py).

For each depth h the cutoff L = (jL + 1/2)/8192 is bisected (tolerance 40 bins of 2^-13) between a cutoff at which the
criterion fails rigorously at an explicit point of the window ('fail': max C_lo >= 2 over the nodes of the interior)
and one at which it certifies the whole interior ('cert': C_hi + w^2 L^2/6 < 2 at every node of a cover of the interior,
so that by Corollary 13.4 there is no pair at depth h at any ordinate of the interior, given no deeper zero; this is
not C_{L,h}(t) < 2 between the nodes).  Each of the two statements is proved; C_{L,h}(t) is not monotone in L, so the
pair is not a proved bracket of the smallest sufficient cutoff (nothing is claimed about cutoffs in between or below
the failing one).  v16.3: 'cert' on the cover (cert21_cost.py), which adds one node beyond each end of the interior.  h = 0.5, 0.4, 0.36 use the primes below 4.2e11 (mom_full.bin),
h = 0.3 those below 1.1e12 (mom_ext.bin).  At h = 0.1 the full cutoff L = 26.763 is evaluated only (it fails).
Output: cost_window.json
"""
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cert21_cost as cc                         # noqa: E402

CALL = 44.57969560805352                         # log(t0/2pi)
BRACKETS = {0.5: (0.55, 0.58, "mom_full.bin", 219246),
            0.4: (0.57, 0.60, "mom_full.bin", 219246),
            0.36: (0.58, 0.6003, "mom_full.bin", 219246),
            0.3: (0.60, 0.6215, "mom_ext.bin", 227133)}


def jl(alpha):
    return int(alpha * CALL * 8192)


def main():
    t = time.time()
    out = dict(calL=CALL, window="[B21+538.498+60, B21+1947.742-60]", tol_bins=40, rows={})
    costs = {}
    for h, (a0, a1, mom, jmax) in BRACKETS.items():
        if mom not in costs:
            costs[mom] = cc.Cost(os.path.join(HERE, mom), jmax)
        f, c = costs[mom].thresholds(h, jl(a0), jl(a1), tol=40)
        out["rows"][str(h)] = dict(fail=f, cert=c, moments=mom)
        print(f"h={h}: fails at L={f['L']:.5f} (C_lo={f['maxC_lo']:.6f} at B+{f['t_at_max']:.3f}), "
              f"holds at L={c['L']:.5f} (C_hi on the cover={c['maxC_hi_cover']:.6f})", flush=True)
    r = costs["mom_full.bin"].at(219246, 0.1)
    out["rows"]["0.1"] = dict(full_cutoff=r, moments="mom_full.bin")
    print(f"h=0.1 at L={r['L']:.5f}: max C_lo={r['maxC_lo']:.4f} at B+{r['t_at_max']:.3f}", flush=True)
    out["seconds"] = time.time() - t
    with open(os.path.join(HERE, "cost_window.json"), "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
