"""cert21_pipeline.py -- the whole computation of Section 17 (the certificate at t0 = B21 + 1243 from the primes).

Steps (a step runs when one of its outputs is missing or older than one of its inputs, i.e. the data files and the
programs it reads; --force runs every step; each skipped step is reported):
  compile   gcc -O3 -march=native -ffp-contract=off  cert21_moments.c, cert21_eval.c
  segments  cert21_segments.py: per-segment Arb constants for [2^20, 4.2e11) (full.seg) and [4.2e11, 1.1e12) (ext.seg)
  moments   cert21_moments: binned moments of the primes, two workers per range (segment split as in the paper's run:
            full.seg at segment 59925, ext.seg at segment 81062), logs log_w0.txt ... log_e1.txt
  small     cert21_lib.small_moments: primes < 2^20 and prime powers p^m <= X (m >= 2), exactly in Arb
  combine   cert21_run.build: mom_full.bin (jL = 219246, L = 26.763...) and mom_ext.bin (jL = 227133, L = 27.726...)
  twiddle   cert21_lib.twiddles: twiddle.bin (e^{2 pi i t/N}, N = 2^22, from Arb)
  ladder1   cert21_certify.py mom_full.bin 219246 ladder_L26p76.json            (H_A = 0.45, H_F = 0.37)
  ladder2   cert21_certify.py mom_ext.bin 227133 ladder_L27p73.json 0.43 0.31
  cost      cert21_cost_run.py   -> cost_window.json
  checks    cert21_checks.py     -> cert21_checks.json  (needs ../data/zeros4.gz)
  binning   cert21_binning.py    -> binning.json  (the bins of the moments are the exact bins; Arb, ~1 s)
Times on two cores (the run of the paper): segments ~10 min, moments ~30 min (full) + ~70 min (ext), small moments
~5 min each, ladder1 22 min, ladder2 11 min, cost ~15 min, checks ~10 min.  Disk: ~0.5 GB.
MANIFEST_intermediate.sha256 lists the SHA-256 of the intermediate files of the paper's run (the .npz files contain
zip metadata; compare their arrays if the hashes differ).

usage: python cert21_pipeline.py [step ...] [--force]        (no step: all)
An independent repetition of Section 17 should use --force: the repository ships the result files of the paper's run
(ladder_*.json, cost_window.json, cert21_checks.json, binning.json); without --force they are recomputed only when the
moments, the twiddle factors or the programs are newer than they are (which is the case after the first steps of a
fresh run, since the intermediate files are not shipped).
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

P0 = 1 << 20
X_FULL, X_EXT = 420_000_000_000, 1_100_000_000_000
SPLIT = {"full.seg": 59925, "ext.seg": 81062}
STEPS = ["compile", "segments", "moments", "small", "combine", "twiddle", "ladder1", "ladder2", "cost", "checks",
         "binning"]
FORCE = "--force" in sys.argv
EVAL = ("cert21_eval", "cert21_lib.py", "cert21_run.py", "twiddle.bin")


def p(name):
    return os.path.join(HERE, name)


def need(*outs, ins=()):
    """True if the step must run: --force, an output missing, or an input newer than the oldest output."""
    if FORCE or not all(os.path.exists(p(o)) for o in outs):
        return True
    oldest = min(os.path.getmtime(p(o)) for o in outs)
    newer = [i for i in ins if os.path.exists(p(i)) and os.path.getmtime(p(i)) > oldest]
    if newer:
        return True
    print(f"   skip: {', '.join(outs)} newer than its inputs (use --force to recompute)", flush=True)
    return False


def run(cmd, log=None):
    print("+", " ".join(cmd), flush=True)
    if log:
        with open(p(log), "w") as fh:
            subprocess.run(cmd, check=True, cwd=HERE, stderr=fh)
    else:
        subprocess.run(cmd, check=True, cwd=HERE)


def nseg(fn):
    return os.path.getsize(p(fn)) // (8 + 4 + 4 + 48 + 16)


def step_compile():
    for src in ("cert21_moments", "cert21_eval"):
        if need(src, ins=(src + ".c",)):
            run(["gcc", "-O3", "-march=native", "-ffp-contract=off", "-o", src, src + ".c", "-lm"])


def step_segments():
    if need("full.seg", ins=("cert21_segments.py",)):
        run([sys.executable, "cert21_segments.py", str(P0), str(X_FULL), "full.seg"])
    if need("ext.seg", ins=("cert21_segments.py", "full.seg")):
        import struct
        with open(p("full.seg"), "rb") as fh:                      # ext starts where full ends
            fh.seek((nseg("full.seg") - 1) * 80)
            B, S = struct.unpack("<QI", fh.read(12))
        run([sys.executable, "cert21_segments.py", str(B + S), str(X_EXT), "ext.seg"])


def step_moments():
    jobs = []
    for seg, outs, logs in (("full.seg", ("full_w0.mom", "full_w1.mom"), ("log_w0.txt", "log_w1.txt")),
                            ("ext.seg", ("ext_w0.mom", "ext_w1.mom"), ("log_e0.txt", "log_e1.txt"))):
        n, s = nseg(seg), SPLIT[seg]
        for (a, b), out, log in zip(((0, s), (s, n)), outs, logs):
            if need(out, ins=(seg, "cert21_moments")):
                jobs.append(subprocess.Popen([p("cert21_moments"), seg, str(a), str(b), out], cwd=HERE,
                                             stderr=open(p(log), "w")))
            if len(jobs) == 2:                                     # two workers
                for j in jobs:
                    assert j.wait() == 0
                jobs = []
    for j in jobs:
        assert j.wait() == 0


def nj_of(files):
    import cert21_lib as cl
    return max(cl.load_mom(p(f))["jlo"] + cl.load_mom(p(f))["nb"] for f in files) + 4


def step_small():
    import numpy as np
    import cert21_lib as cl
    for X, files, out in ((X_FULL, ("full_w0.mom", "full_w1.mom"), "small_moments.npz"),
                          (X_EXT, ("ext_w0.mom", "ext_w1.mom"), "small_moments_ext.npz")):
        if need(out, ins=("cert21_lib.py",) + files):
            Mr, Mi, W = cl.small_moments(X, nj_of(files))
            np.savez(p(out), Mr=Mr, Mi=Mi, W=W)


def step_combine():
    import cert21_run as cr
    if need("mom_full.bin", ins=("full_w0.mom", "full_w1.mom", "small_moments.npz", "cert21_run.py")):
        cr.build([p("full_w0.mom"), p("full_w1.mom")], p("small_moments.npz"), 219246, p("mom_full.bin"))
    if need("mom_ext.bin", ins=("full_w0.mom", "full_w1.mom", "ext_w0.mom", "ext_w1.mom", "small_moments_ext.npz",
                                "cert21_run.py")):
        cr.build([p(f) for f in ("full_w0.mom", "full_w1.mom", "ext_w0.mom", "ext_w1.mom")],
                 p("small_moments_ext.npz"), 227133, p("mom_ext.bin"))


def step_twiddle():
    import cert21_lib as cl
    if need("twiddle.bin", ins=("cert21_lib.py",)):
        cl.twiddles(p("twiddle.bin"))


def step_ladder1():
    if need("ladder_L26p76.json", ins=("mom_full.bin", "cert21_certify.py", "cert21_ladder.py") + EVAL):
        run([sys.executable, "cert21_certify.py", p("mom_full.bin"), "219246", p("ladder_L26p76.json")])


def step_ladder2():
    if need("ladder_L27p73.json", ins=("mom_ext.bin", "cert21_certify.py", "cert21_ladder.py") + EVAL):
        run([sys.executable, "cert21_certify.py", p("mom_ext.bin"), "227133", p("ladder_L27p73.json"), "0.43", "0.31"])


def step_cost():
    if need("cost_window.json", ins=("mom_full.bin", "mom_ext.bin", "cert21_cost.py", "cert21_cost_run.py",
                                     "cert21_ladder.py") + EVAL):
        run([sys.executable, "cert21_cost_run.py"])


def step_checks():
    if need("cert21_checks.json", ins=("cert21_checks.py", "cert21_moments", "mom_full.bin") + EVAL):
        run([sys.executable, "cert21_checks.py"])


def step_binning():
    if need("binning.json", ins=("cert21_binning.py",)):
        run([sys.executable, "cert21_binning.py"])


if __name__ == "__main__":
    todo = [a for a in sys.argv[1:] if not a.startswith("--")] or STEPS
    for s in todo:
        assert s in STEPS, f"unknown step {s}; steps: {STEPS}"
        print(f"== {s}", flush=True)
        globals()["step_" + s]()
