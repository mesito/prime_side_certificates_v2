"""cert21_cost.py -- the price of the one-line criterion on Odlyzko's window at 1.44e20, from the primes (rigorous).

For a level h and L = (jL + 1/2)/8192 the prime side gives, at every node t_m = t0 + m*pi/256 of the window
W = [B21 + 538.498, B21 + 1947.742] (interior: 60 from each end, as on the zero side),
    C_lo(t_m) <= C_{L,h}(t_m) <= C_hi(t_m)          (Theorem 13.2, |J1 - J2| <= E_A/t, |Pole| <= 4 V_H(1/2)/t^2,
                                                     and the proved error bound of the evaluation).
  'cert' : max_W C_hi + w^2 L^2/6 < 2   -> Corollary 13.4 excludes, at every point of W, a pair at depth h
                                            (given no deeper zero): the criterion holds on W, rigorously;
  'fail' : max_W C_lo >= 2               -> C_{L,h}(t) >= 2 at an explicit t in W: the criterion fails, rigorously.
alpha_fail(h) < alpha*(h) <= alpha_cert(h) by bisection over jL (both conditions are evaluated at every step).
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
        self.idx = np.nonzero((st.tau >= W_LO) & (st.tau <= W_HI))[0]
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
        wterm = cla.up(arb(st.w) ** 2 * arb(L) ** 2 / 6)
        k = int(np.argmax(Cw))
        r = dict(jL=jL, L=L, alpha=L / 44.57969560805352, h=h, maxC_hi=float(Cw.max()), maxC_lo=float(Cw.max() - shift),
                 t_at_max=float(st.tau[self.idx[k]] + 1243), cert=bool(Cw.max() + wterm < 2), fail=bool(Cw.max() - shift >= 2),
                 err=info['err'], nodes=int(len(self.idx)))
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
