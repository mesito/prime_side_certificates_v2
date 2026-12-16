"""height21_summary.py -- the cost of the one-line criterion at equal normalised depth y = H*log(T/2pi)
at three heights, and the variance of the count against Theorem 16.1.

Reads results/height21_blocks_{E2,E3,Z21}.npz (written by height21_blocks.py) and writes
results/height21_summary.json with, for every y and every block set,
  - alpha_j: the smallest alpha of the grid AG at which max C < 2 on sub-block j and for every larger
    alpha of the grid (sub-blocks of 9000 consecutive zeros); median, minimum, maximum over j;
  - c = (median alpha - 1/2) * y;
  - kappa = (max C - mean C) / sd C on the sub-block, at alpha_j (median over j);
  - the standard deviation of C over the whole block against sqrt(2 D(L,H)) / L of Theorem 16.1,
    for every alpha of the grid (D from height21.diag_sum).
Numerical observations (zero side, double precision), not certificates.
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import height21 as h21          # noqa: E402
from height21 import psc15      # noqa: E402

out = {}
for name in ("E2", "E3", "Z21"):
    p = os.path.join(psc15.RESULTS, f"height21_blocks_{name}.npz")
    z = np.load(p)
    MX, MN, SD, GS, GM = z["maxC"], z["meanC"], z["sdC"], z["gsd"], z["gmean"]
    Y, AG, calL, nch = z["Y"], z["AG"], float(z["calL"]), int(z["nch"])
    rows = []
    for i, y in enumerate(Y):
        aj = np.array([h21.first_ok(MX[i, :, j] < 2.0, AG) for j in range(nch)])
        kap = []
        for j, a in enumerate(aj):
            if math.isnan(a):
                continue
            k = int(np.argmin(np.abs(AG - a)))
            kap.append((MX[i, k, j] - MN[i, k, j]) / SD[i, k, j])
        a_med = float(np.nanmedian(aj))
        var = []
        for k, a in enumerate(AG):
            if abs(a * 4 - round(a * 4)) > 1e-9:          # alpha = 0.5, 0.75, ..., 1.5
                continue
            s_thm = math.sqrt(h21.var_theorem(float(a), calL, float(y)))
            var.append(dict(alpha=float(a), sd_measured=float(GS[i, k]), sd_theorem=s_thm,
                            ratio=float(GS[i, k] / s_thm), mean=float(GM[i, k]), mean_minus_inv_alpha=float(GM[i, k] - 1 / a)))
        rows.append(dict(y=float(y), h=float(y / calL), blocks=nch, alpha_median=a_med,
                         alpha_min=float(np.nanmin(aj)), alpha_max=float(np.nanmax(aj)),
                         alpha_whole=h21.first_ok(MX[i].max(axis=1) < 2.0, AG),
                         c=(a_med - 0.5) * float(y), kappa_median=float(np.median(kap)) if kap else float("nan"),
                         variance=var))
    out[name] = dict(calL=calL, NZ=int(z["NZ"]), blocks=nch, grid=int(z["grid"]), rows=rows)
    print(name, "calL", round(calL, 4), "sub-blocks", nch)
    for r in rows:
        print(f"  y={r['y']:5.2f}  alpha med {r['alpha_median']:.3f} [{r['alpha_min']:.3f}, {r['alpha_max']:.3f}]"
              f"  c={r['c']:.3f}  kappa={r['kappa_median']:.2f}  sd ratio " +
              " ".join(f"{v['alpha']:.2f}:{v['ratio']:.3f}" for v in r["variance"]))
# the price relation 2 - 1/alpha = kappa sd C at the threshold, with sd C ~ sigma(alpha y) (Remark 16.3):
# for large alpha y, alpha - 1/2 ~ sqrt(log 2 / 2) kappa / y; at finite alpha y the factor sigma / sigma_asym < 1.
def corr(a, y, k):
    lam = a * y
    ratio = math.sqrt(h21.sigma2(a, y)) / (math.sqrt(2 * math.log(2)) / lam)
    return dict(y=float(y), alpha=float(a), lam=lam, sigma_over_asym=ratio, kappa=float(k),
                c_pred=math.sqrt(math.log(2) / 2) * k * ratio, c_meas=(a - 0.5) * y)
price = []
for name in ("E2", "E3", "Z21"):
    for r in out[name]["rows"]:
        if r["y"] >= 4:
            price.append(dict(set=name, **corr(r["alpha_median"], r["y"], r["kappa_median"])))
zs = psc15.load_json("height21_zero_side.json")
for r in zs["alpha_needed"]:
    if r["y"] >= 4:
        price.append(dict(set="Z21 window", **corr(r["alpha_whole"], r["y"], r["at_alpha_whole"]["m"])))
out["price"] = price
for q in price:
    print(f"  {q['set']:10s} y={q['y']:5.2f} alpha={q['alpha']:.3f} sigma/asym={q['sigma_over_asym']:.3f} "
          f"kappa={q['kappa']:.2f} c_pred={q['c_pred']:.2f} c_meas={q['c_meas']:.2f}")
psc15.save_json("height21_summary.json", out)
print("DONE")
