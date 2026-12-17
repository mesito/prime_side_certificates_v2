"""cert21_cost.py -- the price of the one-line criterion on Odlyzko's window at 1.44e20, from the primes (rigorous).

For a level h and L = (jL + 1/2)/8192 the prime side gives, at every node t_m = t0 + m*pi/256,
    C_lo(t_m) <= C_{L,h}(t_m) <= C_hi(t_m)          (Theorem 13.2, |J1 - J2| <= E_A/t, |Pole| <= 4 V_H(1/2)/t^2,
                                                     and the proved error bound of the evaluation).
W = [B21 + 598.498, B21 + 1887.742] is the interior of Odlyzko's window (60 from each end, as on the zero side).
  'cert' : C_hi + w^2 L^2/6 < 2 at every node of the cover of W, i.e. the nodes m with floor(a/delta) <= m <= ceil(b/delta)
           (W = t0 + [a, b], delta = pi/256; consecutive intervals [t_m - w, t_m + w], w = pi/512, overlap, so their union
           contains W; the first and last node lie just outside W)
           -> Corollary 13.4: zeta has no pair at (gamma, h) for any gamma in W, provided zeta has no zero with
              |Re rho - 1/2| > h.  (This is a statement about pairs at every ordinate of W, proved from the nodes; it is
              not the inequality C_{L,h}(t) < 2 at every t of W, which the nodes do not prove.)
  'fail' : C_lo >= 2 at a node of W            -> C_{L,h}(t) >= 2 at an explicit t in W.
(v16.2 and earlier used the nodes inside W for 'cert' too; they leave [a, a + 0.00304] uncovered.  v16.3: the cover.)
Both conditions are evaluated at every step of the bisection over jL.
"""
import math, os, sys, json
import numpy as np
from flint import arb

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cert21_ladder as cla
import cert21_lib as cl

W_LO, W_HI = 538.498 + 60 - 1243, 1947.742 - 60 - 1243      # window interior, tau coordinates


class Cost:
    def __init__(self, mom, jLmax, MMAX=60000):
        self.st = cla.Setup(mom, jLmax, MMAX)
        self.jLmax = jLmax
        st = self.st
        self.idx = np.nonzero((st.tau >= W_LO) & (st.tau <= W_HI))[0]          # nodes in W ('fail')
        m_lo, m_hi = int(math.floor(W_LO / cla.DELTA)), int(math.ceil(W_HI / cla.DELTA))
        self.cov = np.arange(m_lo, m_hi + 1) + st.MMAX                              # cover of W ('cert')
        assert st.tau[self.cov[0]] <= W_LO - 1e-9 and st.tau[self.cov[-1]] >= W_HI + 1e-9   # |tau - m pi/256| < 2e-12
        assert st.w >= math.pi / 512 and len(self.cov) == len(self.idx) + 2
        self.cache = {}

    def at(self, jL, h):
        key = (jL, h)
        if key in self.cache:
            return self.cache[key]
        st = self.st
        st.jL = jL; st.L = (jL + 0.5) / 8192
        C, info = st.Cbar(h, f'cost_{jL}_{h}')
        L = st.L
        # lower bound: C >= (Llo - EA/t - 4V/t^2)/L - (2/L)(S + err); Llo differs from Lup by < 1e-16
        Llo = cla.dn((arb(cl.T0 - st.MMAX * math.pi / 256 - 1) / (2 * arb.pi())).log())
        shift = (st.Lup - Llo) / L + 2 * (2.0 / L) * info['err'] + 2e-13 + 2 * (st.EA(h) / st.tlo + 4 * info['VHhalf'] / st.tlo ** 2) / L
        Cw = C[self.idx]
        Cc = C[self.cov]
        wterm = cla.up(arb(st.w) ** 2 * arb(L) ** 2 / 6)
        k = int(np.argmax(Cw))
        r = dict(jL=jL, L=L, alpha=L / 44.57969560805352, h=h, maxC_hi=float(Cw.max()), maxC_lo=float(Cw.max() - shift),
                 t_at_max=float(st.tau[self.idx[k]] + 1243), maxC_hi_cover=float(Cc.max()),
                 cert=bool(Cc.max() + wterm < 2), fail=bool(Cw.max() - shift >= 2),
                 err=info['err'], nodes=int(len(self.idx)), nodes_cover=int(len(self.cov)))
        self.cache[key] = r
        return r

    def thresholds(self, h, jlo, jhi, tol=40):
        """jlo: 'fail' holds; jhi: 'cert' holds.  Bisection for both."""
        a, b = jlo, jhi
        assert self.at(a, h)['fail'] and self.at(b, h)['cert']
        # largest jL with 'fail'
        lo, hi = a, b
        while hi - lo > tol:
            mid = (lo + hi) // 2
            if self.at(mid, h)['fail']: lo = mid
            else: hi = mid
        jf = lo
        lo, hi = jf, b
        while hi - lo > tol:
            mid = (lo + hi) // 2
            if self.at(mid, h)['cert']: hi = mid
            else: lo = mid
        jc = hi
        return self.at(jf, h), self.at(jc, h)
