"""limit_model_control.py -- control of the Gaussian replacement in limit_model.py (Table 26); not part of any proof.

limit_model.py samples the phases of the primes p < 3000 and replaces all other primes by one centred Gaussian variable
with the same variance.  This script measures the systematic error of that replacement.  It compiles and runs
limit_model_control.c, which evaluates, on the same samples of the phases of the primes p < 30000,
    A   the model of limit_model.py (primes p < 3000 exact, the rest Gaussian), and
    B   the model with the primes p < 30000 exact (the rest Gaussian),
with the Gaussian variable and the uniform variable U integrated out exactly, and reports for every cell (h, c) of
Table 26 the two probabilities, their Monte Carlo standard errors and the paired difference B - A with its standard error.
It also reports
    sqrt(2 A_2) restricted to the primes p <= 2*10^6 and the share of the primes 3000 < p <= 2*10^6 in it,
    the normalised fourth cumulant kappa_4 / sd^4 of the part of -2Y that A replaces by a Gaussian variable
    (the first Edgeworth correction of a tail probability at z standard deviations is (kappa_4/(24 sd^4)) He_4(z)).

Output: results/limit_model_control.json     (two threads, about 4 minutes; seeds fixed; needs gcc with OpenMP)
"""
import json
import os
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import psc15                                   # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "limit_model_control.c")


def main():
    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        exe = os.path.join(tmp, "limit_model_control")
        subprocess.run(["gcc", "-O3", "-march=native", "-fopenmp", "-ffast-math", "-fno-finite-math-only",
                        "-o", exe, SRC, "-lm"], check=True)
        out = subprocess.run([exe], check=True, capture_output=True, text=True,
                             env=dict(os.environ, OMP_NUM_THREADS="2")).stdout
    res = json.loads(out)
    worst_abs, worst_sig = 0.0, 0.0
    for r in res["rows"]:
        sd = r["sqrt2A2_all"]
        r["kappa4_over_sd4"] = r["k4tail_x16"] / sd ** 4
        for c in r["cells"]:
            c["sigmas"] = abs(c["D"]) / c["seD"]
            worst_abs = max(worst_abs, abs(c["D"]))
            worst_sig = max(worst_sig, c["sigmas"])
        print(f"h={r['h']}: sqrt(2A2; p<=2e6)={r['sqrt2A2_le2e6']:.9f}  share(3000<p<=2e6)={100 * r['share_3000_2e6_of_le2e6']:.4f}%"
              f"  kappa4/sd^4={r['kappa4_over_sd4']:.2e}  "
              + "  ".join(f"c={c['c']:g}: B-A={c['D']:+.1e} ({c['sigmas']:.1f} s.e.)" for c in r["cells"]), flush=True)
    res.update(max_abs_difference=worst_abs, max_difference_in_se=worst_sig, P0=3000, P1=30000, PMAX=10 ** 7,
               seconds=time.time() - t0,
               note="paired control of the Gaussian replacement of limit_model.py (Table 26); not part of any proof")
    psc15.save_json("limit_model_control.json", res)
    print(f"largest |B - A| = {worst_abs:.2e}; largest |B - A| / s.e. = {worst_sig:.2f}")


if __name__ == "__main__":
    main()
