"""height21_closure.py ALPHA NPARTS -- the prime side of Theorem 13.2 at 1.44e20 against the zero side
(Odlyzko's window), and the one-line criterion evaluated from the primes alone.

Reads results/height21_prime_a{ALPHA}_part*of{NPARTS}.npz; writes results/height21_closure_a{ALPHA}.json
and results/height21_closure_a{ALPHA}_C.npz (C from the primes on the interior of the window).
The terms J_1 - J_2 + Pole of Theorem 13.2 are O(1/t) = O(1e-20) and are omitted; log(t/2pi) is
constant to 1e-17 over the window and is taken equal to log(Cref/2pi).
"""
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import height21 as h21          # noqa: E402
from height21 import bs, psc15  # noqa: E402

ALPHA, NPARTS = float(sys.argv[1]), int(sys.argv[2])
F, cnt, s1, s2, secs = None, 0, 0.0, 0.0, 0.0
for p in range(NPARTS):
    z = np.load(os.path.join(psc15.RESULTS, f"height21_prime_a{ALPHA:.3f}_part{p}of{NPARTS}.npz"))
    F = z["F"] if F is None else F + z["F"]
    cnt += int(z["cnt"])
    s1 = s1 + z["s1"]
    s2 = s2 + z["s2"]
    secs = max(secs, float(z["seconds"]))
d, HS, C0, Lc, L, N = z["d"], z["H"], int(z["Cref_minus_B"]), float(z["Lc"]), float(z["L"]), int(z["N"])
off, calL, w = h21.load_window()
w.spectrum(L)
tr = C0 + d - off[0]                                   # t - (B + first offset)
inner = (tr > h21.MARGIN) & (tr < w.T1 - h21.MARGIN)
core = (tr > 300.0) & (tr < w.T1 - 300.0)
step = float(d[1] - d[0])
rows, keep = [], {}
for i, H in enumerate(HS):
    Cp = (Lc - 2.0 * F[i].real) / L
    Cz = w.C_at(tr[inner], L, H)
    diff = Cp[inner] - Cz
    dcore = Cp[core] - w.C_at(tr[core], L, H)
    stp, enp = bs.runs(Cp[inner] < 2.0)
    var_diag = 2.0 * s2[i] / L ** 2               # (2/L)^2 * (1/2) sum a_n^2
    rows.append(dict(H=float(H), y=float(H * Lc), points=int(inner.sum()),
                     closure_max=float(np.max(np.abs(diff))), closure_core_max=float(np.max(np.abs(dcore))),
                     closure_mean=float(np.mean(diff)),
                     C_mean=float(Cp[inner].mean()), C_sd=float(Cp[inner].std()),
                     C_min=float(Cp[inner].min()), C_max=float(Cp[inner].max()),
                     pass_share=float(np.mean(Cp[inner] < 2.0)), pass_runs=int(len(stp)),
                     longest_pass=float((enp - stp).max() * step) if len(stp) else 0.0,
                     sd_diag=float(math.sqrt(var_diag)), sd_theorem=float(math.sqrt(h21.sigma2(ALPHA, H * Lc))),
                     sum_a=float(s1[i])))
    keep[f"H{H:.2f}"] = Cp[inner]
    print(rows[-1], flush=True)
psc15.save_json(f"height21_closure_a{ALPHA:.3f}.json",
                dict(alpha=ALPHA, N=N, terms=cnt, Lc=Lc, L=L, Cref_minus_B=C0, grid_step=step,
                     stream_seconds=secs, rows=rows))
np.savez(os.path.join(psc15.RESULTS, f"height21_closure_a{ALPHA:.3f}_C.npz"), tr=tr[inner], **keep)
print("DONE")
