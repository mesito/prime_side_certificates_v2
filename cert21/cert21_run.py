"""cert21_run.py -- evaluation of the prime side of one rung (L, H) at t0 + tau, tau = m*pi/256, |m| <= MMAX,
with a proved error bound; used by cert21_ladder.py and by the tests.

S(tau) = sum_{n < e^L} a_n(H) cos((t0 + tau) log n),  a_n(H) = Lambda(n) n^{-1/2} (1 - log n/L) sech(H log n).
Error budget of S (all added to the bound returned):
  errC   : FFT and combination (cert21_eval.c, Higham Thm 24.2 + explicit rounding bounds)
  errM   : moments, <= E_j per bin and per power (cert21_lib.combine)
  errG   : ghat coefficients, <= errs[a] (cert21_lib.ghat)
  errTr  : truncation of the Taylor series in tauhat (b <= 10) and in the bin offset (a <= 4)
"""
import math, os, struct, subprocess, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cert21_lib as cl

DX = 1.0 / 8192
K = 15
A = 4
BMAX = 10
U = 2.0 ** -53


def build(files, small_npz, jL, out):
    z = np.load(small_npz)
    NJ0 = len(z['W'])
    Mr, Mi, W, E = cl.combine(files, (z['Mr'], z['Mi'], z['W']), NJ0)
    NJ = jL + 1
    Mr, Mi, W, E = Mr[:NJ].copy(), Mi[:NJ].copy(), W[:NJ].copy(), E[:NJ].copy()
    with open(out, 'wb') as f:
        f.write(struct.pack('<2q', NJ, K)); Mr.tofile(f); Mi.tofile(f)
    np.savez(out + '.aux.npz', W=W, E=E)
    return W, E


def evalS(mom, L, H, jL, MMAX, tag):
    aux = np.load(mom + '.aux.npz'); W, E = aux['W'][:jL + 1], aux['E'][:jL + 1]
    assert abs(L - (jL + 0.5) * DX) == 0.0
    gh, errs = cl.ghat(L, H, jL, A)
    gfile = os.path.join(HERE, f'ghat_{tag}.bin')
    with open(gfile, 'wb') as f:
        f.write(struct.pack('<2q', jL, A + 1)); gh.tofile(f)
    ofile = os.path.join(HERE, f'S_{tag}.bin')
    t = time.time()
    r = subprocess.run([os.path.join(HERE, 'cert21_eval'), mom, gfile, os.path.join(HERE, 'twiddle.bin'),
                        str(MMAX), ofile], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    with open(ofile, 'rb') as f:
        mm, DT = struct.unpack('<qd', f.read(16))
        S = np.fromfile(f, dtype='<f8', count=2 * mm + 1)
        tot = np.fromfile(f, dtype='<f8', count=1)[0]
    os.remove(gfile)
    os.remove(ofile)                    # the values are returned; the file is not kept
    thmax = MMAX * math.pi / 256 * DX / 2 * (1 + 1e-12)
    eth = math.exp(thmax)
    SW = float(np.sum(W)) * (1 + 1e-12)
    absg = np.abs(gh).sum(axis=0)
    errM = float(np.sum(E * absg)) * eth * (1 + 1e-9)
    errG = sum(errs) * eth * SW * 1.000001
    errTr = SW * 1.000001 * 1.05 * (thmax ** (BMAX + 1) / math.factorial(BMAX + 1) * eth) + 1e-20 * SW
    err = (tot + errM + errG + errTr) * (1 + 1e-9)
    return S, err, dict(errC=tot, errM=errM, errG=errG, errTr=errTr, secs=time.time() - t, SW=SW)
