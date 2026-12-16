"""cert21_checks.py -- two checks of the evaluation of Section 17 (they are not part of the proof).

(1) FFT evaluator against a direct sum in ball arithmetic.  For the prime powers n < e^L, L = 147634.5/8192 < log 2^26, the moments
    are built by the same programs as in the proof (cert21_segments.py, cert21_moments.c, cert21_lib.small_moments,
    cert21_run.build; files test.*, small_test.npz, mom_test.bin), and S(tau) = sum a_n(H) cos((t0 + tau) log n),
    H = 0.3, is evaluated by cert21_eval at all nodes |m| <= 480000 with its error bound.  At the
    three nodes m = 0, 400000, -123457 the same sum is computed directly in Arb (200 bits).
(2) Prime side against Odlyzko's zeros.  At L = 219246.5/8192 (the cutoff of the first ladder) and H = 0.5, 0.4, 0.36
    the prime side C = log(t/2pi)/L - (2/L) S (the O(1/t) terms are below 1e-19) at the nodes tau = m pi/256,
    |tau| <= 300, m = 0 mod 4, is compared with the zero side computed from the 10^4 zeros of the table zeros4
    (height21.Window: the zeros of the window and the mean density outside; double precision, NUFFT tolerance 1e-7).
Output: cert21_checks.json
"""
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import cert21_lib as cl                                  # noqa: E402
import cert21_run as cr                                  # noqa: E402

X_TEST, JL_TEST, H_TEST = 1 << 26, 147634, 0.3
NODES = (0, 400000, -123457)


def build_test():
    import subprocess
    import cert21_segments as cs
    if not os.path.exists(os.path.join(HERE, "test.seg")):
        cs.main(1 << 20, X_TEST, os.path.join(HERE, "test.seg"))
    if not os.path.exists(os.path.join(HERE, "test.mom")):
        n = os.path.getsize(os.path.join(HERE, "test.seg")) // 80
        subprocess.run([os.path.join(HERE, "cert21_moments"), "test.seg", "0", str(n), "test.mom"], cwd=HERE, check=True)
    if not os.path.exists(os.path.join(HERE, "small_test.npz")):
        d = cl.load_mom(os.path.join(HERE, "test.mom"))
        Mr, Mi, W = cl.small_moments(X_TEST, d["jlo"] + d["nb"] + 4)
        np.savez(os.path.join(HERE, "small_test.npz"), Mr=Mr, Mi=Mi, W=W)
    if not os.path.exists(os.path.join(HERE, "mom_test.bin")):
        cr.build([os.path.join(HERE, "test.mom")], os.path.join(HERE, "small_test.npz"), JL_TEST,
                 os.path.join(HERE, "mom_test.bin"))


def direct_arb(L, H, ms):
    from flint import arb, ctx
    import psc15
    ctx.prec = 200
    ns, lps, _ = psc15.prime_powers(X_TEST)
    t0 = arb(cl.T0)
    ts = [t0 + arb(m) * arb.pi() / 256 for m in ms]
    Lb, Hb = arb(L), arb(H)
    acc = [arb(0) for _ in ms]
    pcache = {}
    for n, lp in zip(ns.tolist(), lps.tolist()):
        p = int(round(math.exp(lp)))
        if p not in pcache:
            pcache = {p: arb(p).log()}
        if math.log(n) > L + 1e-9:
            continue
        x = arb(n).log()
        if float(x.upper()) >= L:
            assert float(x.lower()) >= L
            continue
        w = pcache[p] / arb(n).sqrt() * (1 - x / Lb) / (Hb * x).cosh()
        for i, t in enumerate(ts):
            acc[i] += w * (t * x).cos()
    nterms = int(np.sum(np.log(ns.astype(float)) < L))
    return [(float(a.mid()), float(a.rad())) for a in acc], nterms


def check_direct():
    build_test()
    L = (JL_TEST + 0.5) / 8192
    S, err, info = cr.evalS(os.path.join(HERE, "mom_test.bin"), L, H_TEST, JL_TEST, 480000, "chk")
    t = time.time()
    dvals, nterms = direct_arb(L, H_TEST, NODES)
    rows = []
    for m, (dv, dr) in zip(NODES, dvals):
        fv = float(S[m + 480000])
        rows.append(dict(m=m, fft=fv, direct=dv, direct_radius=dr, diff=abs(fv - dv)))
    return dict(L=L, H=H_TEST, X=X_TEST, terms=nterms, error_bound=float(err), rows=rows,
                max_diff=max(r["diff"] for r in rows), seconds_direct=time.time() - t, err_parts=info)


def check_zeros():
    import height21
    off = height21.load_zeros4()
    calL = height21.calL_window(off)
    W = height21.Window(off, calL)
    jL = 219246
    L = (jL + 0.5) / 8192
    W.spectrum(L + 1.0)
    Lc0 = 44.57969560805352                    # log(t0/2pi)
    MM = 24500
    m = np.arange(-MM, MM + 1)
    tau = m * math.pi / 256
    sel = (np.abs(tau) <= 300) & (m % 4 == 0)
    tr = 1243.0 + tau[sel] - off[0]
    out = {}
    for H in (0.5, 0.4, 0.36):
        S, err, _ = cr.evalS(os.path.join(HERE, "mom_full.bin"), L, H, jL, MM, f"zc{H}")
        Cp = Lc0 / L - (2.0 / L) * S[sel]
        Cz = W.C_at(tr, L, H)
        d = np.abs(Cp - Cz)
        k = int(np.argmax(d))
        out[str(H)] = dict(max_abs_diff=float(d.max()), mean_abs_diff=float(d.mean()), at_tau=float(tau[sel][k]),
                           nodes=int(sel.sum()), maxC=float(Cp.max()), errS=float(err))
        print(f"H={H}: max|C_prime - C_zeros| = {d.max():.3e} over {sel.sum()} nodes", flush=True)
    return dict(L=L, jL=jL, window_core="|tau| <= 300, every 4th node", rows=out)


if __name__ == "__main__":
    res = {}
    res["zeros"] = check_zeros()
    res["direct"] = check_direct()
    print("direct:", res["direct"]["max_diff"], "bound", res["direct"]["error_bound"])
    with open(os.path.join(HERE, "cert21_checks.json"), "w") as fh:
        json.dump(res, fh, indent=1)
