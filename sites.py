"""sites.py -- structure of the hardest sites (double precision; descriptive).

(a) ladder: for the last level of the certified ladder (results/ladder_L11_bw.json and
    ..._nodes.npz) the nodes with the largest certified upper bounds C_up, one per cluster,
    with the zeros around them (zeros6).
(b) block E2: at the failing sites of the cell (alpha, h) = (1.2, 0.10) of block_scan.py,
    the number of zeros within one mean spacing of the maximum of C, against the same
    statistic at all grid points.
Output: results/sites.json
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import psc15
import block_scan


def ladder_sites(n_sites=6, sep=2.0):
    lad = psc15.load_json("ladder_L11_bw.json")
    z = np.load(os.path.join(psc15.RESULTS, "ladder_L11_bw_nodes.npz"))
    t = 14 + z["k"] / 50.0
    cup = z["Cup"][:, -1]
    ok = t <= lad["ends"][-1]
    Z = psc15.load_zeros6()
    order = np.argsort(-np.where(ok, cup, -np.inf))
    rows, used = [], []
    for j in order:
        if all(abs(t[j] - u) > sep for u in used):
            used.append(t[j])
            ms = 2 * math.pi / math.log(t[j] / (2 * math.pi))        # mean spacing
            i = np.searchsorted(Z, t[j])
            near = Z[max(i - 3, 0):i + 3]
            gaps = np.diff(near) / ms
            rows.append(dict(t=float(t[j]), C_up=float(cup[j]), mean_spacing=ms,
                             zeros=[float(x) for x in near],
                             zeros_within_one_spacing=int(np.sum(np.abs(Z[max(i - 20, 0):i + 20] - t[j]) <= ms)),
                             smallest_gap=float(gaps.min())))
            if len(rows) == n_sites:
                break
    return dict(level_H=lad["levels"][-2], sites=rows)


def block_sites(alpha=1.2, h=0.10):
    blk = block_scan.Block("E2")
    L = alpha * blk.calL
    blk.spectrum(L)
    c = blk.C(L, h)
    st, en = block_scan.runs(c >= 2.0)
    ms = 2 * math.pi / blk.calL
    Z = blk.zr
    counts = []
    for a, b in zip(st, en):
        tt = blk.tg[a + int(np.argmax(c[a:b]))]
        counts.append(int(np.searchsorted(Z, tt + ms) - np.searchsorted(Z, tt - ms)))
    rng = np.random.default_rng(3)
    tt = blk.tg[rng.integers(0, len(blk.tg), 200000)]
    allc = np.searchsorted(Z, tt + ms) - np.searchsorted(Z, tt - ms)
    hist = {str(k): int(np.sum(np.array(counts) == k)) for k in sorted(set(counts))}
    return dict(alpha=alpha, h=h, sites=int(len(st)), zeros_within_one_spacing_hist=hist,
                min=int(min(counts)), median=float(np.median(counts)),
                all_points_mean=float(allc.mean()), all_points_share_ge4=float(np.mean(allc >= 4)),
                sites_share_ge4=float(np.mean(np.array(counts) >= 4)))


if __name__ == "__main__":
    out = dict(ladder=ladder_sites(), block_E2=block_sites())
    for r in out["ladder"]["sites"]:
        print(r)
    print(out["block_E2"])
    psc15.save_json("sites.json", out)
