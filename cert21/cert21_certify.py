"""cert21_certify.py -- the certified two-sided ladder at t0 = B21 + 1243 (Theorem 14.2' with Lemma 14.1', Abel form).

usage: python3 cert21_certify.py MOMFILE JL OUTJSON
Writes OUTJSON (all rungs: h_{i-1}, h_i, interval, nodes, max C-bar, max Far, min slack, error of S) and a log.
Every number that enters (L1')-(L3') is an upper/lower bound with a proved error (see cert21_run.py, cert21_lib.py).
"""
import json, math, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cert21_ladder as cla
import cert21_lib as cl

mom, jL, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
HA, HF = (float(sys.argv[4]), float(sys.argv[5])) if len(sys.argv) > 5 else (0.45, 0.37)
st = cla.Setup(mom, jL, 480000)
st.vcells = 64
logf = open(out + '.log', 'w')


def log(*a, **k):
    print(*a, file=logf, flush=True)


t = time.time()
sched = cla.schedule2(5880, 40, HA, (-1100, 900), (-705, 705), HF, p=0.5, smin=3, tail=(10, 10))
h, rows = cla.run(st, -5880, 5880, sched, eta_min=3e-4, log=log, tagp=os.path.basename(out) + '_')
res = dict(t0=str(cl.T0), B21=str(cl.B21), L=st.L, jL=jL, X_primes='all prime powers below e^L', MMAX=st.MMAX,
           node_spacing='pi/256', w=st.w, wterm=st.wterm, Lup=st.Lup, tlo=st.tlo, Ebar=st.Ebar,
           counting='Bellotti-Wong (0.10076, 0.24460, 8.08344)', schedule=dict(HA=HA, HF=HF), h=h, rows=rows,
           seconds=time.time() - t)
json.dump(res, open(out, 'w'), indent=1)
log('done', len(rows), 'rungs, final h', h[-1], 'seconds', time.time() - t)
