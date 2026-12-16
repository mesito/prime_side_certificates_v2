"""height21_blocks.py E2|E3|Z21 [NZ] -- the one-line criterion at equal normalised depth
y = H * log(T/2pi) at three heights (8.4e9, 3.06e10, 1.44e20).

For every y in Y and alpha in AG (L = alpha*calL, H = y/calL) the counting function C_{L,H} is evaluated
on the grid of the block (zero side, as in block_scan.py) and the following are stored:
  - per sub-block of NZ consecutive zeros: max, mean and standard deviation of C;
  - over the whole block: mean and standard deviation of C (against Theorem 16.1 and Remark 16.3).
Output: results/height21_blocks_{name}.npz
"""
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import height21 as h21          # noqa: E402
from height21 import bs, psc15  # noqa: E402

Y = np.array([1.05, 2.1, 4.2, 6.3, 10.5, 16.8])
AG = np.round(np.arange(0.50, 1.6001, 0.025), 3)

name = sys.argv[1]
NZ = int(sys.argv[2]) if len(sys.argv) > 2 else 9000
t0 = time.time()
if name == "Z21":
    off, calL, blk = h21.load_window()
else:
    blk = bs.Block(name)
calL = blk.calL
blk.spectrum(AG.max() * calL)
zidx = np.searchsorted(blk.zr, blk.tg)                 # zeros below each grid point
nch = max(1, int((zidx[-1] - zidx[0]) // NZ))
edges = np.searchsorted(zidx, zidx[0] + NZ * np.arange(nch + 1))
cnt = np.diff(edges).astype(float)
print(name, "calL", round(calL, 6), "grid", len(blk.tg), "sub-blocks", nch, "of", NZ, "zeros", flush=True)
shape = (len(Y), len(AG), nch)
MX, MN, SD = np.empty(shape), np.empty(shape), np.empty(shape)
GM, GS = np.empty(shape[:2]), np.empty(shape[:2])
for i, y in enumerate(Y):
    h = y / calL
    for k, a in enumerate(AG):
        c = blk.C(a * calL, h)
        GM[i, k], GS[i, k] = c.mean(), c.std()
        seg = [c[edges[j]:edges[j + 1]] for j in range(nch)]
        MX[i, k] = [s.max() for s in seg]
        MN[i, k] = [s.mean() for s in seg]
        SD[i, k] = [s.std() for s in seg]
    print(f"y = {y}: {time.time() - t0:.0f} s", flush=True)
np.savez(os.path.join(psc15.RESULTS, f"height21_blocks_{name}.npz"), maxC=MX, meanC=MN, sdC=SD,
         gmean=GM, gsd=GS, Y=Y, AG=AG, NZ=NZ, calL=calL, nch=nch, grid=len(blk.tg))
print("DONE", round(time.time() - t0, 1))
