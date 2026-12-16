"""cert21_ladder.py -- the two-sided ladder (Theorem 14.2') at t0 = B21 + 1243, from the prime powers below e^L.

Statement certified: zeta has no zero rho with |Re rho - 1/2| >= h_J and Im rho in [t0 + a_J, t0 + b_J].
Inputs: the binned prime moments (cert21_moments.c + cert21_lib.small_moments), the counting bound (eq:Z) with the
constants of Bellotti-Wong, Arb constants.  No zero of zeta and no value of zeta is used.

Nodes: tau_m = m*pi/256 (exact), t_m = t0 + tau_m; w = pi/512 rounded up; the intervals [t_m - w, t_m + w] of
consecutive nodes overlap, so the nodes m_lo..m_hi with tau_{m_lo} <= a, tau_{m_hi} >= b cover [a, b].
"""
import math, os, sys, time, json
import numpy as np
from flint import arb, ctx

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import cert21_lib as cl
import cert21_run as cr
import ladder_constants as lc

BW = (0.10076, 0.24460, 0.08344e2)
DELTA = math.pi / 256


def up(x):
    return math.nextafter(float(arb(x).upper()), math.inf)


def dn(x):
    return math.nextafter(float(arb(x).lower()), -math.inf)


class Setup:
    def __init__(self, mom, jL, MMAX):
        ctx.prec = 200
        self.mom, self.jL, self.MMAX = mom, jL, MMAX
        self.L = (jL + 0.5) / 8192
        Lb = arb(self.L)
        R = arb(MMAX) * arb.pi() / 256
        t0 = arb(cl.T0); thi = t0 + R; tlo = t0 - R
        self.Lup = up((thi / (2 * arb.pi())).log())
        self.tlo = dn(tlo)
        A, B, C = [arb(str(v)) for v in ('0.10076', '0.24460', '8.08344')]
        self.Ebar = up(A * thi.log() + B * thi.log().log() + C)
        self.AB = up(A + B)
        self.G = lc.Gstar()
        self.tv, self.sup = lc.r_bounds(int(math.ceil(self.L)))   # r on [0, ceil(L)] covers [0, L] for every cutoff <= L
        self.w = up(arb.pi() / 512)
        self.wterm = up(arb(self.w) ** 2 * Lb ** 2 / 6)
        # O(1/t) pieces of the far bound, per layer (see far()): bounded by 1e-17
        self.small = up((2 * (thi.log() + 1) + 2 * (thi.log() + 3)) / tlo)
        assert self.small < 1e-17
        self.vcells = 64
        self.m = np.arange(-MMAX, MMAX + 1)
        self.tau = self.m * DELTA

    def EA(self, H):
        return up(2 * arb(H) * arb(self.G) + 2 / arb(self.L) + arb(self.tv) + arb(self.sup))

    def Cbar(self, H, tag):
        S, err, info = cr.evalS(self.mom, self.L, H, self.jL, self.MMAX, tag)
        VH = cl.V_layer(self.L, H, 0.5, 0.5, cells=64)
        base = up((arb(self.Lup) + arb(self.EA(H)) / arb(self.tlo) + 4 * arb(VH) / arb(self.tlo) ** 2) / arb(self.L))
        C = base - (2.0 / self.L) * S + (2.0 / self.L) * err + 1e-13
        info.update(err=err, base=base, VHhalf=VH)
        return C, info

    def far(self, idx, layers, H):
        """upper bound of the negative part of the deep zeros' contribution (Lemma 14.1', Abel form):
        Far(t) = (2/L) sum_k (Vh_k - Vh_{k+1}) G_k(t) + (2 Vh_1/L) * small,  G_k = B+(t,B_k) + B-(t,A_k) (+small),
        Vh_k = max_{j>=k} v_j, v_j >= sup_{y in [h_j, h_{j-1}]} V^-_H(y)  (V^- = V - 2/L), Vh_{m+1} = 0."""
        tau = self.tau[idx]
        out = np.zeros(len(idx))
        v = [cl.V_layer(self.L, H, hk, hk1, cells=self.vcells, minus=True) for (a, b, hk, hk1) in layers]
        m = len(v)
        Vh = list(v)
        for k in range(m - 2, -1, -1):
            Vh[k] = max(Vh[k], Vh[k + 1])
        c1 = self.Lup / (2 * math.pi) * (1 + 1e-12)
        for k, (a, b, hk, hk1) in enumerate(layers):
            wk = Vh[k] - (Vh[k + 1] if k + 1 < m else 0.0)
            if wk <= 0:
                continue
            Dp = (b - tau) - 1e-10; Dm = (tau - a) - 1e-10      # |tau - m*pi/256| < 2e-12
            assert np.all(Dp > 0.5) and np.all(Dm > 0.5)
            G = c1 * (1 / Dp + 1 / Dm) + 2 * self.Ebar * (1 / Dp ** 2 + 1 / Dm ** 2) + self.AB / (self.tlo * Dp)
            out += wk * G
        out *= 2 / self.L
        if m:
            out += (2 * Vh[0] / self.L) * 2 * self.small
        return out * (1 + 1e-11) + 1e-10, v

def run(st, a1, b1, shrink, eta_min=2e-4, max_rungs=200, core=None, log=print, tagp='lad', Cfun=None):
    """sequential certification; shrink(i, a, b, H) -> new (a, b) for rung i >= 2 (H = h_{i-1})."""
    h = [0.5]; layers = []; rows = []
    a, b = a1, b1
    for i in range(1, max_rungs + 1):
        H = h[-1]
        if i > 1:
            a, b = shrink(i, a, b, H)
            if core is not None and (a > core[0] or b < core[1]):
                log(f'stop: interval would leave the core at rung {i}'); break
        mlo = int(math.floor(a / DELTA)) - 1; mhi = int(math.ceil(b / DELTA)) + 1
        assert -st.MMAX <= mlo and mhi <= st.MMAX
        idx = np.arange(mlo, mhi + 1) + st.MMAX
        C, info = (Cfun or st.Cbar)(H, f'{tagp}{i}')
        Cn = C[idx]
        F, Vs = st.far(idx, layers, H) if layers else (np.zeros(len(idx)), [])
        s0 = 2 - Cn - F - st.wterm
        smin = float(s0.min())
        eta = math.floor(1.5 / st.L * smin * (1 - 1e-6) * 1e6) / 1e6
        if eta < eta_min:
            log(f'stop at rung {i}: eta {eta:.2e} < eta_min (H={H:.6f}, max C={Cn.max():.5f}, max Far={F.max():.2e})')
            break
        hn = H - eta
        # (L2) check, rigorous up to double rounding of O(1) numbers (guard 1e-9)
        s = 2 - (2.0 / 3.0) * eta * st.L * (1 + 1e-15) - F - Cn
        assert float((s - st.wterm).min()) > 1e-9
        # (L3): consecutive nodes 2*(pi/512) apart, w >= pi/512, first node <= a, last >= b
        assert st.tau[idx[0]] <= a and st.tau[idx[-1]] >= b and st.w >= math.pi / 512
        k = int(np.argmax(Cn))
        rows.append(dict(i=i, H=H, h=hn, eta=eta, a=a, b=b, nodes=len(idx), maxC=float(Cn.max()),
                         tau_maxC=float(st.tau[idx[k]]), maxFar=float(F.max()), minslack=float((s - st.wterm).min()),
                         Vmax=max(Vs) if Vs else 0.0, errS=info['err'], secs=info.get('secs', 0.0)))
        log(f"rung {i:3d} H={H:.6f} -> h={hn:.6f} eta={eta:.6f} I=[{a:9.2f},{b:9.2f}] maxC={Cn.max():.5f} "
            f"maxFar={F.max():.2e} minslack={rows[-1]['minslack']:.2e} errS={info['err']:.1e}", flush=True)
        layers.append((a, b, hn, H))
        h.append(hn)
    return h, rows


def schedule(core_half, full_half, h_end, p=2.0, smin=40.0, center=0.0):
    """half-width W(H) = core_half + (full_half - core_half) * ((H - h_end)/(1/2 - h_end))^p, decreasing by >= smin."""
    def f(i, a, b, H):
        half = (b - a) / 2
        x = max(0.0, (H - h_end) / (0.5 - h_end))
        target = core_half + (full_half - core_half) * x ** p
        new = min(target, half - smin)
        return center - new, center + new
    return f


def schedule2(phaseA_half, sA, HA, startB, final, HF, p=0.5, smin=3.0, tail=(10.0, 10.0)):
    """phase A (H > HA): symmetric, shrinking by sA per rung from phaseA_half.
    phase B/C (HF <= H <= HA): from interval startB at HA towards final at HF, a(H) = aF + (aB - aF) x^p, x = (H-HF)/(HA-HF).
    below HF: shrink by tail = (left, right) per rung.  Always shrink each side by >= smin."""
    (aB, bB), (aF, bF) = startB, final
    def f(i, a, b, H):
        if H > HA:
            na, nb = a + sA, b - sA
        elif H >= HF:
            x = (H - HF) / (HA - HF)
            na = aF + (aB - aF) * x ** p; nb = bF + (bB - bF) * x ** p
        else:
            na, nb = a + tail[0], b - tail[1]
        na = max(na, a + smin); nb = min(nb, b - smin)
        return na, nb
    return f
