"""run_all_v15.py -- runs the whole chain of the v15 sections (Sections 12-15 of the paper)
and regenerates every number and table from the result files.

    python run_all_v15.py            everything (about 25 minutes on two cores)
    python run_all_v15.py certified  only the certified ladder (about 2.5 minutes, no data file)

Order (each step writes into results/):
    ladder_constants.py              certified constants (Arb)
    ladder_certify.py                Theorem 14.3: plan + certification (Arb), Bellotti-Wong constants
    ladder_certify.py --counting ismail --Tb 10130     Remark 14.4
    validate_identity.py             Theorem 13.2 and Lemma 13.3 against zeros (double precision)
    optimal_checks.py                Propositions 12.7, 12.9 (double precision)
    block_scan.py E2, E3             Section 13.4 (double precision, zero side)
    sites.py                         hardest sites
    dirichlet_L.py                   Section 15 (double precision)
    gen_tex.py                       numbers and tables of the paper
"""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
STEPS = [
    ("certified", ["ladder_constants.py"]),
    ("certified", ["ladder_certify.py"]),
    ("all", ["ladder_certify.py", "--counting", "ismail", "--Tb", "10130"]),
    ("all", ["validate_identity.py"]),
    ("all", ["block_scan.py", "E2"]),
    ("all", ["block_scan.py", "E3"]),
    ("all", ["optimal_checks.py"]),
    ("all", ["sites.py"]),
    ("all", ["dirichlet_L.py"]),
    ("all", ["gen_tex.py"]),
]

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    for name in ("block_scan_E2_cells.json", "block_scan_E3_cells.json"):      # restart files of block_scan.py
        p = os.path.join(HERE, "results", name)
        if mode == "all" and os.path.exists(p):
            os.remove(p)
    for kind, cmd in STEPS:
        if mode == "certified" and kind != "certified":
            continue
        t0 = time.time()
        print(">>>", " ".join(cmd), flush=True)
        subprocess.run([sys.executable] + cmd, cwd=HERE, check=True)
        print(f"<<< {cmd[0]} done in {time.time() - t0:.0f} s", flush=True)
    print("ALL DONE")
