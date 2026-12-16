"""height21_zero_side.py -- the one-line criterion C_{L,H}(t) < 2 on Odlyzko's window of 10^4 zeros at
height 1.44e20 (zero side, double precision; numerical observations, not certificates).

  (1) the table rho_min = 2/max C and the number of failing sites over the grid of (alpha, h);
  (2) for every level h: the smallest alpha (grid step 0.01) at which max C < 2 on the whole interior
      of the window, and on consecutive sub-windows of length 2U, U = 30, 100;
  (3) the optimal kernel of Proposition 12.7 (zero-side Gram form, as in block_scan.py) at
      alpha = 0.5, 0.6, 0.7 on every tenth grid point.

Output: results/height21_zero_side.json
"""
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import height21 as h21          # noqa: E402
from height21 import bs, psc15  # noqa: E402

t0 = time.time()
off, calL, w = h21.load_window()
nz_int = int(np.sum((w.zr > h21.MARGIN) & (w.zr < w.T1 - h21.MARGIN)))
print(f"calL = {calL:.6f}, span {w.T1:.3f}, interior zeros {nz_int}, grid {len(w.tg)}", flush=True)
w.spectrum(1.65 * calL)
out = dict(calL=calL, B=str(h21.B21), first_offset=float(off[0]), last_offset=float(off[-1]), span=w.T1,
           margin=h21.MARGIN, dt=h21.DT, interior_zeros=nz_int, grid_points=int(len(w.tg)))

# ---------------------------------------------------------------- (1) table over (alpha, h)
alphas = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5]
hs = [0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50]
cells = []
for al in alphas:
    for h in hs:
        c = w.C(al * calL, h)
        st, en = bs.runs(c >= 2.0)
        cells.append(dict(alpha=al, h=h, y=h * calL, max_C=float(c.max()), mean_C=float(c.mean()),
                          sd_C=float(c.std()), rho_min=float(2 / c.max()), sites=int(len(st)),
                          fail_share=float(np.mean(c >= 2.0))))
out["cells"] = cells
print("table done", round(time.time() - t0, 1), flush=True)

# ---------------------------------------------------------------- (2) alpha needed per level
agrid = np.round(np.arange(0.50, 1.6001, 0.01), 2)
levels = hs + [round(y / calL, 6) for y in (1.05, 2.1, 4.2, 6.3, 10.5)]
need = []
for h in levels:
    row = dict(h=h, y=h * calL)
    maxC = np.empty(len(agrid))
    Ms = {U: np.empty((len(agrid), len(w.tg) // int(round(2 * U / h21.DT)))) for U in (30.0, 100.0)}
    for k, a in enumerate(agrid):
        c = w.C(a * calL, h)
        maxC[k] = c.max()
        for U, M in Ms.items():
            npts = int(round(2 * U / h21.DT))
            M[k] = c[:M.shape[1] * npts].reshape(M.shape[1], npts).max(axis=1)
    row["alpha_whole"] = h21.first_ok(maxC < 2.0, agrid)
    a_star = row["alpha_whole"]
    if not math.isnan(a_star):
        c = w.C(a_star * calL, h)
        row["at_alpha_whole"] = dict(mean=float(c.mean()), sd=float(c.std()), max=float(c.max()),
                                     m=float((c.max() - c.mean()) / c.std()))
    for U, M in Ms.items():
        ap = np.array([h21.first_ok(M[:, j] < 2.0, agrid) for j in range(M.shape[1])])
        row[f"n_windows_{int(U)}"] = int(M.shape[1])
        row[f"alpha_U{int(U)}_min"] = float(np.nanmin(ap))
        row[f"alpha_U{int(U)}_median"] = float(np.nanmedian(ap))
        row[f"alpha_U{int(U)}_max"] = float(np.nanmax(ap))
    need.append(row)
    print(row, flush=True)
out["alpha_needed"] = need
print("alpha needed done", round(time.time() - t0, 1), flush=True)

# ---------------------------------------------------------------- (3) optimal kernel
RV = bs.RV
sel = (w.tg > RV + 2) & (w.tg < w.T1 - RV - 2)
tt = w.tg[sel][::10]                      # step 0.05
opt = []
for al, h in [(0.5, 0.5), (0.5, 0.3), (0.5, 0.1), (0.5, 0.05), (0.6, 0.5), (0.6, 0.3), (0.6, 0.1),
              (0.7, 0.3), (0.7, 0.1)]:
    L = al * calL
    g = bs.Gram(L, h, calL)
    ro = np.empty(len(tt))
    rb = np.empty(len(tt))
    for k, t in enumerate(tt):
        i0, i1 = np.searchsorted(w.zr, [t - RV - 2, t + RV + 2])
        ro[k], rb[k] = g.rho(w.zr[i0:i1] - t)
    cbox = w.C(L, h)[sel][::10]
    opt.append(dict(alpha=al, h=h, points=int(len(tt)), box_pass_share=float(np.mean(cbox < 2.0)),
                    opt_pass_share=float(np.mean(ro > 1.0)), opt_rho_min=float(ro.min()),
                    opt_rho_median=float(np.median(ro)), opt_rho_max=float(ro.max()),
                    gain_median=float(np.median(ro / rb)),
                    box_vs_gram_maxdiff=float(np.max(np.abs(2 / cbox - rb)))))
    print(opt[-1], flush=True)
out["optimal"] = opt
out["seconds"] = round(time.time() - t0, 1)
psc15.save_json("height21_zero_side.json", out)
print("DONE", out["seconds"])
