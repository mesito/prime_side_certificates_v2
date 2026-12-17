"""run_all.py -- runs the chain of Sections 12-17 of the paper and regenerates every number and table.

    python run_all.py              Sections 12-16 and the light steps of 17 (about 2 hours on two cores)
    python run_all.py certified    only the certified ladder of Section 14 (about 2.5 minutes, no data file)
    python run_all.py height21     only Section 16 (about 75 minutes; needs data/zeros4.gz)
    python run_all.py cert21       Section 17: the whole chain of cert21/cert21_pipeline.py (several hours, ~0.5 GB)
    python run_all.py cert21 --force   the same, every step recomputed even where its result file exists (use this for an
                                   independent repetition: the repository ships the result files of the paper's run)
    python run_all.py tex          only gen_tex.py (numbers and tables from the result files)

Order (each step writes into results/ or cert21/):
    ladder_constants.py, ladder_certify.py (+ --counting ismail --Tb 10130)     Section 14 (certified)
    validate_identity.py, optimal_checks.py, block_scan.py E2|E3, sites.py       Sections 12-14 (double precision)
    dirichlet_L.py                                                                Section 15
    height21_*.py, plot_height21.py                                               Section 16
    cert21/cert21_pipeline.py (only with the argument cert21), necessity.py, limit_model.py, limit_model_control.py, plot_cert21.py     Section 17
    gen_tex.py                                                                    numbers and tables
    check_sync.py MANUSCRIPT.tex      (separately) checks that a manuscript prints exactly these numbers and tables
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
    ("height21", ["height21_prime.py", "0.5", "0", "2"]),
    ("height21", ["height21_prime.py", "0.5", "1", "2"]),
    ("height21", ["height21_closure.py", "0.5", "2"]),
    ("height21", ["height21_moments.py"]),
    ("height21", ["height21_zero_side.py"]),
    ("height21", ["height21_blocks.py", "E2"]),
    ("height21", ["height21_blocks.py", "E3"]),
    ("height21", ["height21_blocks.py", "Z21"]),
    ("height21", ["height21_summary.py"]),
    ("height21", ["plot_height21.py"]),
    ("cert21heavy", [os.path.join("cert21", "cert21_pipeline.py")]),
    ("cert21", ["necessity.py"]),
    ("cert21", ["limit_model.py"]),
    ("cert21", ["limit_model_control.py"]),
    ("cert21", ["plot_cert21.py"]),
    ("tex", ["gen_tex.py"]),
]
GROUPS = {"all": {"certified", "all", "height21", "cert21", "tex"}, "certified": {"certified"},
          "height21": {"height21", "tex"}, "cert21": {"cert21heavy", "cert21", "tex"}, "tex": {"tex"}}

if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    flags = [a for a in sys.argv[1:] if a.startswith("--")]
    assert set(flags) <= {"--force"}, f"unknown option {flags}; only --force (passed to cert21_pipeline.py)"
    mode = args[0] if args else "all"
    assert mode in GROUPS, f"unknown mode {mode}; one of {sorted(GROUPS)}"
    for name in ("block_scan_E2_cells.json", "block_scan_E3_cells.json"):      # restart files of block_scan.py
        p = os.path.join(HERE, "results", name)
        if mode == "all" and os.path.exists(p):
            os.remove(p)
    for kind, cmd in STEPS:
        if kind not in GROUPS[mode]:
            continue
        if kind == "cert21heavy":
            cmd = cmd + flags
        t0 = time.time()
        print(">>>", " ".join(cmd), flush=True)
        subprocess.run([sys.executable] + cmd, cwd=HERE, check=True)
        print(f"<<< {cmd[0]} done in {time.time() - t0:.0f} s", flush=True)
    print("ALL DONE")
