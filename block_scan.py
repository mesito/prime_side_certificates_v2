"""block_scan.py -- the one-line criterion C_{L,h}(t) < 2 on whole blocks of zeros
(Section 13.4; double precision, zero side; numerical observations, not certificates).

For a block of consecutive zeros (E2: 772 719 zeros near 8.436e9; E3: 2 000 000 zeros near
3.061e10) the counting function C_{L,h}(t) = (1/L) sum_gamma K^_h(gamma - t) is evaluated on
the grid of step 0.01 by one type-1 NUFFT of the zeros and one real FFT per (alpha, h):
        L = alpha * log(T/2pi),   prime cutoff X = (T/2pi)^alpha.
A "failing site" is a maximal run of grid points with C >= 2.  At the failing sites the
optimal kernel of Proposition 12.7 is computed in the basis of the even Legendre
polynomials of degree <= 2(NB-1) on [-L/2, L/2] (zero-side Gram matrix).

Usage:  python block_scan.py E2|E3 [--quick]
Output: results/block_scan_{E2,E3}.json
"""
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import psc15

DT = 0.01
MARGIN = 1000.0      # distance kept from the ends of the block
NB = 20              # even Legendre functions of degree 0, 2, ..., 2(NB-1)
RV = 300.0           # frequency window of the Gram integral
OPT_MAX_SITES = 250  # the optimal kernel is computed when a cell has at most this many sites


class Block:
    def __init__(self, name):
        Z = psc15.load_block(name)
        self.name, self.Z = name, Z
        self.T0, self.T1 = float(Z[0]), float(Z[-1])
        self.Tm = 0.5 * (self.T0 + self.T1)
        self.calL = math.log(self.Tm / (2 * math.pi))
        span = self.T1 - self.T0
        self.nfft = 1 << int(math.ceil(math.log2((span + 4 * MARGIN) / DT)))
        self.P = self.nfft * DT
        self.dx = 2 * math.pi / self.P
        self.zr = Z - self.T0
        self.k0 = int(math.ceil(MARGIN / DT))
        self.k1 = int(math.floor((span - MARGIN) / DT))
        self.tg = self.k0 * DT + DT * np.arange(self.k1 - self.k0 + 1)    # t - T0 on the interior
        self.S = None

    def spectrum(self, Lmax):
        import finufft
        M = int(math.ceil(Lmax / self.dx)) + 2
        x = (self.zr * self.dx) % (2 * np.pi)
        f = finufft.nufft1d1(x, np.ones(len(x), dtype=np.complex128), 2 * M, isign=1, eps=1e-9)
        self.S = f[M:]                 # S(x_m) = sum_gamma exp(i gamma' x_m), m = 0..M-1
        self.xm = self.dx * np.arange(M)

    def C(self, L, h):
        """C_{L,h} on the interior grid (zeros of the block + mean-density tail outside)."""
        a = np.zeros(self.nfft // 2 + 1, dtype=np.complex128)
        m = int(math.floor(L / self.dx)) + 1
        a[:m] = np.conj(self.S[:m]) * psc15.kH(self.xm[:m], L, h)
        c = np.fft.irfft(a, self.nfft)[self.k0:self.k1 + 1] * (self.nfft * self.dx / L)
        dens = self.calL / (2 * math.pi)
        c += dens * 2.0 / L ** 2 * (1.0 / self.tg + 1.0 / (self.T1 - self.T0 - self.tg))
        return c

    def C_at(self, tr, L, h):
        """C_{L,h} at arbitrary points t - T0 = tr (type-2 NUFFT)."""
        import finufft
        m = int(math.floor(L / self.dx)) + 1
        A = self.S[:m] * psc15.kH(self.xm[:m], L, h)
        full = np.concatenate((np.conj(A[:0:-1]), A))            # modes -(m-1)..(m-1)
        if len(full) % 2 == 0:
            full = np.concatenate((full, [0]))
        x = (-(np.asarray(tr) * self.dx)) % (2 * np.pi)
        v = finufft.nufft1d2(x, full.astype(np.complex128), isign=1, eps=1e-7, modeord=0).real
        dens = self.calL / (2 * math.pi)
        return v * self.dx / L + dens * 2.0 / L ** 2 * (1.0 / np.asarray(tr) + 1.0 / (self.T1 - self.T0 - np.asarray(tr)))


def runs(mask):
    """maximal runs of True: arrays (start, stop) with stop exclusive."""
    d = np.diff(np.concatenate(([0], mask.view(np.int8), [0])))
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


# ------------------------------------------------------------------ optimal kernel (zero-side Gram)
class Gram:
    def __init__(self, L, h, calL):
        from scipy.special import spherical_jn
        self.L, self.h, self.calL = L, h, calL
        self.dv = min(0.02, h / 12.0)
        self.v = (np.arange(int(RV / self.dv)) + 0.5) * self.dv
        B = np.empty((len(self.v), NB))
        for i in range(NB):
            n = 2 * i
            B[:, i] = (-1) ** i * math.sqrt((2 * n + 1) * L) * spherical_jn(n, self.v * L / 2)
        self.B = B
        self.BtB = B.T @ B * self.dv

    def rho(self, u):
        """rho_top = 2 <1, G^{-1} 1> for the zero offsets u = gamma - t (|u| <= RV + 2).
        D(v) + D(-v), D(v) = sum_gamma sigma_h(v - u_gamma), sigma_h(w) = sech(pi w/2h)/(2h),
        by linear deposition of the zeros on the v-grid and one convolution."""
        h, dv = self.h, self.dv
        reach = int(12 * h / dv) + 2
        n = len(self.v)
        hist = np.zeros(n + 2 * reach + 2)
        for s in (1.0, -1.0):
            uu = s * u
            uu = uu[(uu > -reach * dv) & (uu < RV + reach * dv)]
            pos = uu / dv - 0.5 + reach            # fractional index in hist
            i0 = np.floor(pos).astype(np.int64)
            fr = pos - i0
            np.add.at(hist, i0, 1 - fr)
            np.add.at(hist, i0 + 1, fr)
        ker = 1.0 / (2 * h) / np.cosh(np.pi / (2 * h) * dv * np.arange(-reach, reach + 1))
        D = np.convolve(hist, ker, mode="same")[reach:reach + n]
        dens = self.calL / (2 * np.pi)
        G = (self.B * D[:, None]).T @ self.B * dv - 2 * dens * self.BtB + self.calL * np.eye(NB)
        e = np.zeros(NB)
        e[0] = math.sqrt(self.L)
        return 2 * float(e @ np.linalg.solve(G, e)), 2 * self.L / G[0, 0]


def optimal_at_sites(blk, L, h, c, st, en):
    """for every failing run: minimum over its grid points of rho_top of the optimal kernel."""
    g = Gram(L, h, blk.calL)
    Z = blk.zr
    out = []
    for a, b in zip(st, en):
        pts = np.unique([a, b - 1, a + int(np.argmax(c[a:b]))])
        r = math.inf
        for k in pts:
            t = blk.tg[k]
            i0, i1 = np.searchsorted(Z, [t - RV - 2, t + RV + 2])
            r = min(r, g.rho(Z[i0:i1] - t)[0])
        out.append(r)
    return np.array(out)


def scan(name, quick=False):
    t0 = time.time()
    blk = Block(name)
    alphas = [0.75, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.8, 2.0, 2.5]
    hs = [0.02, 0.05, 0.10, 0.15, 0.20, 0.30]
    if name == "E3":
        alphas = [0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.6, 1.8, 2.0]
        hs = [0.05, 0.10, 0.15, 0.20, 0.30]
    if quick:
        alphas, hs = [0.9, 1.3], [0.10, 0.20]
    blk.spectrum(max(alphas) * blk.calL)
    print(f"{name}: {len(blk.Z)} zeros, calL = {blk.calL:.4f}, nfft = 2^{int(math.log2(blk.nfft))}, "
          f"grid points {len(blk.tg)}, spectrum in {time.time() - t0:.0f} s", flush=True)
    cells = []
    cache = os.path.join(psc15.RESULTS, f"block_scan_{name}_cells.json")
    cached = None
    if os.path.exists(cache) and not quick:
        import json
        cached = json.load(open(cache))
        cells, alphas = cached["cells"], []
    for al in alphas:
        L = al * blk.calL
        for h in hs:
            c = blk.C(L, h)
            st, en = runs(c >= 2.0)
            cell = dict(alpha=al, h=h, max_C=float(c.max()), rho_min=float(2 / c.max()), sites=int(len(st)),
                        mean_C=float(c.mean()))
            if 0 < len(st) <= OPT_MAX_SITES and not quick:
                ro = optimal_at_sites(blk, L, h, c, st, en)
                cell.update(opt_remaining=int(np.sum(ro <= 1.0)), opt_rho_min=float(ro.min()),
                            opt_gain_median=float(np.median(ro / (2 / np.array([c[a:b].max() for a, b in zip(st, en)])))))
            cells.append(cell)
            print(cell, flush=True)
    out = dict(block=name, n_zeros=int(len(blk.Z)), T0=blk.T0, T1=blk.T1, calL=blk.calL, dt=DT, margin=MARGIN,
               grid_points=int(len(blk.tg)), NB=NB, RV=RV, cells=cells)
    if cached is not None:
        out["growth"] = cached["growth"]

    # -------- growth with the number of covered zeros (simple kernel, h = 0.10)
    if not quick and cached is None:
        h = 0.10
        al_grid = [round(0.90 + 0.05 * i, 2) for i in range(13)]
        Ns = [1000, 4000, 16000, 64000, 256000]
        zidx = np.searchsorted(blk.zr, blk.tg)            # zero index of every grid point
        frac = {N: [] for N in Ns}
        for al in al_grid:
            c = blk.C(al * blk.calL, h)
            bad = zidx[c >= 2.0]
            for N in Ns:
                nb = (zidx[-1] - zidx[0]) // N
                hit = np.unique((bad - zidx[0]) // N)
                hit = hit[hit < nb]
                frac[N].append(1.0 - len(hit) / nb)
        a50 = {}
        for N in Ns:
            f = np.array(frac[N])
            j = np.flatnonzero(f >= 0.5)
            if len(j) == 0 or j[0] == 0:
                a50[N] = None
            else:
                j = j[0]
                a50[N] = float(al_grid[j - 1] + (0.5 - f[j - 1]) / (f[j] - f[j - 1]) * 0.05)
        out["growth"] = dict(h=h, alphas=al_grid, pass_fraction={str(N): frac[N] for N in Ns},
                             alpha50={str(N): a50[N] for N in Ns},
                             inner_zeros=int(zidx[-1] - zidx[0]),          # zeros between the first and last grid point
                             blocks={str(N): int((zidx[-1] - zidx[0]) // N) for N in Ns})
        print("alpha50:", a50, flush=True)
        psc15.save_json(f"block_scan_{name}_cells.json", dict(cells=cells, growth=out["growth"]))

    # -------- tight pairs: far part of C at the midpoints against the density of Theorem E
    if name == "E2" and not quick:
        Z = blk.Z
        tm = 0.5 * (Z[1:] + Z[:-1])
        g = Z[1:] - Z[:-1]
        dens = np.log(tm / (2 * np.pi)) / (2 * np.pi)
        sel = np.flatnonzero((g * dens < 0.15) & (tm - blk.T0 > MARGIN) & (blk.T1 - tm > MARGIN))
        d0 = blk.calL / (2 * np.pi)
        rows = []
        xs, ws = psc15.gl_panels(0.0, 200.0, 2000)
        S = np.sinc(xs)
        dS = (np.cos(np.pi * xs) - S) / xs
        rho = 1 - S ** 2 - 3 / np.pi ** 2 * dS ** 2
        for al, h in [(0.75, 0.10), (0.9, 0.05), (0.9, 0.10), (1.0, 0.10), (1.2, 0.10), (1.2, 0.02)]:
            L = al * blk.calL
            Cm = blk.C_at(tm[sel] - blk.T0, L, h)
            near = 2 * psc15.Khat(g[sel] / 2, L, h) / L
            far = Cm - near
            pred = 2 * float(np.sum(ws * rho * psc15.Khat(xs / d0, L, h))) / L + 2 * 2 * d0 ** 2 / (L ** 2 * 200.0)
            rows.append(dict(alpha=al, h=h, pairs=int(len(sel)), far_mean=float(far.mean()), thmE=pred,
                             ratio=float(far.mean() / pred), pass_fraction=float(np.mean(Cm < 2.0))))
            print(rows[-1], flush=True)
        out["tight_pairs"] = rows
    out["seconds"] = round(time.time() - t0, 1)
    psc15.save_json(f"block_scan_{name}{'_quick' if quick else ''}.json", out)


if __name__ == "__main__":
    scan(sys.argv[1], quick="--quick" in sys.argv)
