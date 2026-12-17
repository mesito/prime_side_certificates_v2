"""gen_tex.py -- every number and table of Sections 12--17 of the paper, generated from the
result files in results/ (nothing is typed by hand).

Writes, into the directory given as argument (default results/tex/):
    v16_numbers.tex      macros  \\vn{key}
    tab_validA.tex, tab_blockE2.tex, tab_blockE3.tex, tab_blockopt.tex, tab_growth.tex,
    tab_tight.tex, tab_ladder.tex, tab_laddersites.tex, tab_optsites.tex,
    tab_dirclosure.tex, tab_dirscan.tex, tab_dhcomp.tex, tab_dirbigq.tex,
    tab_h21prime.tex, tab_h21cost.tex, tab_h21y.tex,
    tab_c21.tex, tab_c21cost.tex, tab_c21nec.tex, tab_c21limit.tex
                         (Section 17; from cert21/*.json, results/necessity.json and results/limit_model.json)
Rounding: certified upper bounds are rounded up, certified lower bounds (slacks) down;
double-precision observations are rounded to nearest.

Usage:  python gen_tex.py [outdir]
"""
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import psc15

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(psc15.RESULTS, "tex")
os.makedirs(OUT, exist_ok=True)
NUM = {}


def ti(n):
    """integer with thin spaces"""
    s = f"{int(n):,}"
    return s.replace(",", "\\,")


def tf(x, d):
    """decimal with thin spaces in the integer part"""
    s = f"{x:,.{d}f}"
    return s.replace(",", "\\,")


def up(x, d):
    return math.ceil(x * 10 ** d - 1e-12) / 10 ** d


def dn(x, d):
    return math.floor(x * 10 ** d + 1e-12) / 10 ** d


def sci(x, d=1):
    """a x 10^b in TeX (math mode content)"""
    if x == 0:
        return "0"
    b = int(math.floor(math.log10(abs(x))))
    a = x / 10 ** b
    if round(a, d) >= 10:
        a, b = a / 10, b + 1
    return f"{a:.{d}f}\\times10^{{{b}}}"


def write(name, text):
    with open(os.path.join(OUT, name), "w") as f:
        f.write(text)
    print("wrote", name)


def table(label, caption, colspec, head, rows, size="\\footnotesize", tabcolsep=None, note=None):
    t = ["\\begin{table}[ht]\\centering" + size + (f"\\setlength\\tabcolsep{{{tabcolsep}}}" if tabcolsep else ""),
         f"\\caption{{{caption}}}\\label{{{label}}}",
         f"\\begin{{tabular}}{{{colspec}}}\\toprule", head + "\\\\\\midrule"]
    t += [r + "\\\\" for r in rows]
    t += ["\\bottomrule\\end{tabular}"]
    if note:
        t += [f"\\par\\smallskip\\parbox{{0.95\\textwidth}}{{\\footnotesize {note}}}"]
    t += ["\\end{table}", ""]
    return "\n".join(t)


# ------------------------------------------------------------------ constants, validation
cst = psc15.load_json("ladder_constants_L11.json")
NUM["Gstar"] = f"{up(cst['Gstar'], 6):.6f}"
NUM["TVr"] = f"{up(cst['TV_r'], 6):.6f}"
NUM["supr"] = f"{up(cst['sup_r'], 6):.6f}"
NUM["EAhalf"] = f"{up(cst['levels']['500']['E_A'], 4):.4f}"

val = psc15.load_json("validate_identity.json")
A = val["theorem_A"]
NUM["valNzeros"] = ti(A["n_zeros"])
NUM["valNpoints"] = str(A["n_points"])
NUM["valTmin"] = f"{A['t_min']:g}"
NUM["valTmax"] = f"{A['t_max']:g}"
lm = val["lemmas"]
NUM["valNlemma"] = ti(lm["n"])
NUM["valFtwo"] = "$" + sci(lm["F2_min_pair"]) + "$"
NUM["valFthree"] = "$" + sci(lm["F3_min_margin"]) + "$"
NUM["valFfour"] = f"{lm['F4_max_ratio']:.4f}"
rows = []
for r in A["rows"]:
    rows.append(f"${r['H']:g}$ & ${sci(r['max_abs_zero_minus_prime'])}$ & ${r['max_J_times_t']:.4f}$ & ${up(r['E_A'], 4):.4f}$ & "
                f"${r['max_pole_times_t2']:.4f}$ & ${up(r['four_V_half'], 4):.4f}$")
write("tab_validA.tex", table(
    "tab:validA",
    f"Validation of Theorem~\\ref{{thm:A}} at $L=11$: zero side \\eqref{{eq:Cdef}} against prime side \\eqref{{eq:Aabs}} at "
    f"{A['n_points']} points $t\\in[{A['t_min']:g},{A['t_max']:g}]$ (double precision), and the observed sizes of the error terms against the bounds \\eqref{{eq:Abounds}}.",
    "cccccc",
    "$H$ & $\\max|L\\,C^{\\mathrm{zero}}-L\\,C^{\\mathrm{prime}}|$ & $\\max t\\,|J_1-J_2|$ & $E_A(H)$ & $\\max t^2|\\mathrm{Pole}|$ & $4V_H(\\frac12)$",
    rows))

# ------------------------------------------------------------------ block scans
def block_table(name, label, height):
    d = psc15.load_json(f"block_scan_{name}.json")
    al = sorted({c["alpha"] for c in d["cells"]})
    hs = sorted({c["h"] for c in d["cells"]})
    cm = {(c["alpha"], c["h"]): c for c in d["cells"]}
    rows = []
    for a in al:
        cells = []
        for h in hs:
            c = cm[a, h]
            cells.append(f"${c['rho_min']:.3f}$ ({ti(c['sites'])})" if c["sites"] else f"$\\mathbf{{{c['rho_min']:.3f}}}$")
        rows.append(f"${a:g}$ & " + " & ".join(cells))
    cap = (f"Block {name} ({ti(d['n_zeros'])} zeros at height ${height}$, $\\cL={d['calL']:.3f}$): $\\rho_{{\\min}}=2/\\max_tC_{{L,h}}(t)$ "
           f"for the box kernel, $L=\\alpha\\cL$, over {ti(d['grid_points'])} grid points, and in parentheses the number of failing sites "
           f"(maximal runs with $C\\ge2$). Bold: the whole block passes. Zero side, double precision.")
    write(f"tab_block{name}.tex", table(label, cap, "c" + "c" * len(hs), "$\\alpha$ & " + " & ".join(f"$h={h:g}$" for h in hs), rows,
                                         tabcolsep="5pt"))
    return d, cm


dE2, cmE2 = block_table("E2", "tab:blockE2", "8.44\\times10^{9}")
dE3, cmE3 = block_table("E3", "tab:blockE3", "3.06\\times10^{10}")
NUM["EtwoGrid"] = ti(dE2["grid_points"])
NUM["EthreeGrid"] = ti(dE3["grid_points"])
NUM["EtwoSitesA"] = ti(cmE2[0.9, 0.1]["sites"])
NUM["EtwoSitesB"] = ti(cmE2[0.9, 0.2]["sites"])
dev = max(abs(c["mean_C"] * c["alpha"] - 1) for d in (dE2, dE3) for c in d["cells"])
NUM["meanDev"] = sci(up(dev, 7), 1)
for (a, h) in [(1.4, 0.1), (1.1, 0.15), (1.0, 0.2), (0.9, 0.3)]:      # facts quoted in the text
    assert cmE2[a, h]["sites"] == 0 and cmE3[a, h]["sites"] == 0, (a, h)
assert cmE2[1.3, 0.1]["sites"] > 0 and cmE3[1.3, 0.1]["sites"] > 0 and cmE2[1.0, 0.15]["sites"] > 0 and cmE3[1.0, 0.15]["sites"] > 0
assert cmE2[0.9, 0.2]["sites"] > 0 and cmE3[0.9, 0.2]["sites"] > 0 and cmE2[0.75, 0.3]["sites"] > 0
assert all(cmE2[a, 0.02]["sites"] > 0 for a in sorted({c["alpha"] for c in dE2["cells"]}))

rows, gd, gs = [], [], []
for name, d in (("E2", dE2), ("E3", dE3)):
    for c in d["cells"]:
        if "opt_rho_min" in c:
            rows.append(f"{name} & ${c['alpha']:g}$ & ${c['h']:g}$ & ${c['rho_min']:.3f}$ & {c['sites']} & {c['opt_remaining']} & "
                        f"${c['opt_rho_min']:.3f}$ & ${c['opt_gain_median']:.3f}$")
            (gd if c["h"] >= 0.1 else gs).append(c["opt_gain_median"])
NUM["optGainDeepMin"], NUM["optGainDeepMax"] = f"{min(gd):.3f}", f"{max(gd):.3f}"
NUM["optGainShallowMin"], NUM["optGainShallowMax"] = f"{min(gs):.3f}", f"{max(gs):.3f}"
write("tab_blockopt.tex", table(
    "tab:blockopt",
    "The optimal kernel of Proposition~\\ref{prop:optimal} at the failing sites of the box kernel (cells with at most $250$ failing sites): "
    "$\\rho_{\\min}$ of the box kernel, number of failing sites, number of sites which still fail with the optimal kernel "
    "($\\rho_{\\mathrm{top}}\\le1$ at one of three points of the site), smallest $\\rho_{\\mathrm{top}}$ over the sites, and median gain "
    "$\\rho_{\\mathrm{top}}/(2/C)$. Zero-side Gram matrix, $20$ even Legendre functions, double precision.",
    "cccccccc", "block & $\\alpha$ & $h$ & $\\rho_{\\min}$ (box) & sites & still failing & $\\min\\rho_{\\mathrm{top}}$ & median gain", rows))

Ns = [1000, 4000, 16000, 64000, 256000]
rows = []
fits = {}
for name, d in (("E2", dE2), ("E3", dE3)):
    a50 = [d["growth"]["alpha50"][str(N)] for N in Ns]
    nb = [d["n_zeros"] // N for N in Ns]
    rows.append(f"{name} & " + " & ".join(f"${a:.3f}$" for a in a50))
    if "blocks" in d["growth"]:                     # stored by block_scan.py (v16.3); no data file needed
        blocks = [d["growth"]["blocks"][str(N)] for N in Ns]
    else:                                           # older result files: the same count from the zeros
        Zb = psc15.load_block(name)
        zr = Zb - Zb[0]
        inner = int(np.searchsorted(zr, math.floor((zr[-1] - 1000.0) / 0.01) * 0.01)
                    - np.searchsorted(zr, math.ceil(1000.0 / 0.01) * 0.01))
        blocks = [inner // N for N in Ns]
    rows.append("\\quad blocks & " + " & ".join(str(b) for b in blocks))
    res = []
    for f in (np.sqrt(np.log(Ns)), np.log(Ns), np.log(np.log(Ns))):
        M = np.vstack([np.ones(len(Ns)), f]).T
        co = np.linalg.lstsq(M, np.array(a50), rcond=None)[0]
        res.append(float(np.sqrt(np.mean((M @ co - np.array(a50)) ** 2))))
    fits[name] = res
    NUM["growthFit" + name] = ",\\,".join(f"{r:.3f}" for r in res)
write("tab_growth.tex", table(
    "tab:growth",
    "Cutoff exponent $\\alpha_{50}(N)$ at which half of the blocks of $N$ consecutive zeros pass entirely at depth $h=0.1$ (box kernel), "
    "and the number of blocks.",
    "lccccc", "$N$ & " + " & ".join(f"${ti(N)}$" for N in Ns), rows))

tp = dE2["tight_pairs"]
NUM["tightPairs"] = ti(tp[0]["pairs"])
NUM["tightRatioMin"] = f"{min(r['ratio'] for r in tp):.3f}"
NUM["tightRatioMax"] = f"{max(r['ratio'] for r in tp):.3f}"
tpm = {(r["alpha"], r["h"]): r for r in tp}
NUM["tightPassA"] = f"{100 * tpm[0.9, 0.1]['pass_fraction']:.1f}\\%"
NUM["tightPassB"] = f"{100 * tpm[1.2, 0.1]['pass_fraction']:.1f}\\%"
rows = [f"${r['alpha']:g}$ & ${r['h']:g}$ & ${100 * r['pass_fraction']:.1f}\\%$ & ${r['far_mean']:.4f}$ & ${r['thmE']:.4f}$ & ${r['ratio']:.3f}$"
        for r in tp]
write("tab_tight.tex", table(
    "tab:tight",
    f"The {ti(tp[0]['pairs'])} tight pairs of E2 (normalised gap $<0.15$): share of midpoints with $C_{{L,h}}<2$, mean far part of $C$ at the "
    "midpoint, and the far part predicted from the density $\\varrho$ of zeros around a tight pair.",
    "cccccc", "$\\alpha$ & $h$ & pass & far part (mean) & predicted & ratio", rows))

# ------------------------------------------------------------------ ladder
lad = psc15.load_json("ladder_L11_bw.json")
assert lad["certified"] is True
ABC = [float(x) for x in lad["ABC"]]
NUM["ladEnd"] = tf(lad["final_end"], 2)
NUM["ladX"] = tf(2 * lad["final_end"], 2)
NUM["ladTb"] = tf(lad["Tb"], 0)
NUM["ladPowers"] = ti(lad["n_prime_powers"])
NUM["ladPrimes"] = ti(lad["n_primes"])
NUM["ladMaxPower"] = ti(lad["largest_prime_power"])
NUM["ladNodes"] = ti(lad["n_nodes"])
NUM["ladDensity"] = f"{lad['nodes_per_unit']:.2f}"
NUM["ladArbSeconds"] = f"{lad['seconds']['arb']:.0f}"
NUM["ladPlanSeconds"] = f"{lad['seconds']['plan']:.1f}"
NUM["ladCertSeconds"] = f"{lad['seconds']['certify']:.1f}"
NUM["ladPilotDiff"] = sci(up(lad["pilot_vs_arb_maxdiff"], 10), 1)
NUM["ladBuffer"] = f"{lad['buffer']:.2f}"
NUM["ladAlphaEnd"] = f"{lad['L'] / math.log(1e4 / (2 * math.pi)):.2f}"
ebar = lambda abc, T: abc[0] * math.log(T) + abc[1] * math.log(math.log(T)) + abc[2]
NUM["EbarBW"] = f"{ebar([float(x) for x in psc15.COUNTING['bw']], 1e4):.2f}"
NUM["EbarIsm"] = f"{ebar([float(x) for x in psc15.COUNTING['ismail']], 1e4):.2f}"
ism = psc15.load_json("ladder_L11_ismail.json")
assert ism["certified"] is True
NUM["ismTb"] = tf(ism["Tb"], 0)
NUM["ismEnd"] = tf(ism["final_end"], 2)
NUM["ismNodes"] = ti(ism["n_nodes"])
NUM["ismBuffer"] = f"{ism['buffer']:.2f}"
rows = []
L = lad["L"]
for r in lad["per_level"]:
    m = str(int(round(r["H"] * 1000)))
    c = cst["levels"][m]
    eta = r["H"] - r["h_next"]
    vs = "--" if r["level"] == 1 else f"${up(c['V_sup'], 3):.3f}$"
    far = "$0$" if r["level"] == 1 else f"${up(r['max_far'], 4):.4f}$"
    rows.append(f"{r['level']} & ${r['H']:g}$ & ${r['h_next']:g}$ & ${2 / 3 * eta * L:.4f}$ & ${up(c['E_A'], 4):.4f}$ & ${up(c['V_half'], 3):.3f}$ & {vs} & "
                f"${tf(r['end'], 2)}$ & {ti(r['nodes'])} & ${up(r['max_Cup'], 4):.4f}$ & {far} & ${dn(r['min_slack_interior'], 4):.4f}$")
write("tab_ladder.tex", table(
    "tab:ladder",
    f"The certified ladder of Theorem~\\ref{{thm:ladderrun}}: $L=11$, counting constants of \\cite{{BW2024}}, $T_b={tf(lad['Tb'], 0)}$. "
    "Step $i$ uses the kernel at level $H=h_{i-1}$ and clears the depths $[h_i,h_{i-1})$ up to $\\hat E_i$. Constants rounded up; "
    "$\\max\\bar C$ and $\\max\\mathrm{Far}$ over the nodes $t_j\\le\\hat E_i$; the smallest slack $s_{i,j}$ is taken over the nodes with "
    "$t_j<\\hat E_i-50$ (nearer to the end the far-zero term uses up the slack, and $\\hat E_i$ is placed where the planned slack falls to $0.03$).",
    "rccccccccccc",
    "$i$ & $h_{i-1}$ & $h_i$ & $\\frac23\\eta_iL$ & $E_A$ & $V_H(\\frac12)$ & $V_H^\\ast$ & $\\hat E_i$ & nodes & $\\max\\bar C$ & $\\max\\mathrm{Far}$ & $\\min s$",
    rows, size="\\scriptsize", tabcolsep="3.5pt"))

st = psc15.load_json("sites.json")
rows = []
for r in st["ladder"]["sites"]:
    z = r["zeros"]
    i = int(np.argmin(np.diff(z)))
    rows.append(f"${tf(r['t'], 2)}$ & ${up(r['C_up'], 4):.4f}$ & ${z[i]:.3f},\\ {z[i + 1]:.3f}$ & ${r['smallest_gap']:.3f}$ & {r['zeros_within_one_spacing']}")
write("tab_laddersites.tex", table(
    "tab:laddersites",
    f"Nodes with the largest certified bounds $\\bar C$ at the last level ($H={st['ladder']['level_H']:g}$, $L=11$), one per cluster, with the "
    "nearest pair of zeros, its gap in units of the mean spacing, and the number of zeros within one mean spacing of the node "
    "(zeros from \\cite{Odlyzko}, for description only).",
    "ccccc", "node $t_j$ & $\\bar C$ & nearest pair of zeros & gap & zeros within one spacing", rows))
b = st["block_E2"]
NUM["siteN"] = str(b["sites"])
NUM["siteMin"] = {3: "three", 4: "four"}.get(b["min"], str(b["min"]))
NUM["siteMean"] = f"{b['all_points_mean']:.2f}"

oc = psc15.load_json("optimal_checks.json")
dv = 0.0
for r in oc["mean_density"]:
    dv = max(dv, abs(r["mu_closed"] / r["mu_numeric"] - 1), abs(r["res_closed"] / r["res_numeric"] - 1),
             abs(r["rho_top"] / r["two_alpha"] - 1), abs(r["turan_const"] / r["turan_const_closed"] - 1))
    assert r["turan_max_ratio"] <= 1.0
NUM["optClosedDev"] = "$" + sci(max(dv, 1e-16), 0) + "$"
rows, gains = [], []
for r in oc["ladder_sites"]:
    rows.append(f"${tf(r['t'], 2)}$ & ${r['H']:g}$ & ${r['alpha']:.3f}$ & ${r['C_prime_side']:.4f}$ & ${r['rho_box_prime']:.4f}$ & ${r['rho_box_gram']:.4f}$ & "
                f"${r['rho_opt']:.4f}$ & ${r['gain']:.3f}$")
    gains.append(r["gain"])
    if abs(r["t"] - 7005.08) < 1e-9 and abs(r["H"] - 0.106) < 1e-9:
        NUM["optLehmerC"] = f"{r['C_prime_side']:.4f}"
        NUM["optLehmerAlpha"] = f"{r['alpha']:.2f}"
        assert r["C_prime_side"] < 2
NUM["optGainMin"], NUM["optGainMax"] = f"{min(gains):.3f}", f"{max(gains):.3f}"
write("tab_optsites.tex", table(
    "tab:optsites",
    "Box kernel against the optimal kernel at four sites ($L=11$): $C_{L,H}(t)$ from the prime side \\eqref{eq:Aabs}, $2/C$, the same from "
    "the zero-side Gram matrix (a check of the Gram matrix), $\\rho_{\\mathrm{top}}$ of the optimal kernel, and the gain. Double precision.",
    "cccccccc", "$t$ & $H$ & $\\alpha=L/\\cL$ & $C$ (primes) & $2/C$ (primes) & $2/C$ (Gram) & $\\rho_{\\mathrm{top}}$ & gain", rows))

# ------------------------------------------------------------------ Dirichlet
dl = psc15.load_json("dirichlet_L.json")
rows = []
for r in dl["closure"]:
    name = {(5, 1): "\\chi_5(2,\\cdot)", (5, 2): "\\chi_5(4,\\cdot)", (13, 1): "\\chi_{13}(2,\\cdot)"}[(r["q"], r["j"])]
    rows.append(f"${name}$ & {'odd' if r['parity'] else 'even'} & ${r['t']:g}$ & ${r['H']:g}$ & ${math.exp(r['L']):.1f}$ & ${r['C_prime']:.7f}$ & "
                f"${r['C_zero']:.7f}$ & ${sci(max(r['diff'], 1e-9))}$ & {r['zeros_found']}")
NUM["dirClosureMax"] = "$" + sci(up(max(r["diff"] for r in dl["closure"]), 7), 0) + "$"
NUM["dirClosureXmax"] = f"{max(math.exp(r['L']) for r in dl['closure']):.0f}"
write("tab_dirclosure.tex", table(
    "tab:dirclosure",
    "Closure of \\eqref{eq:Cchi}: prime side against zero side (zeros of $L(s,\\chi)$ and $L(s,\\bar\\chi)$ with $0<\\gamma\\le600$, located with "
    "python-flint; last column: number of zeros found). Conrey labels; $e^L=(qt/2\\pi)^{0.9}$. Double precision.",
    "ccccccccc", "$\\chi$ & parity & $t$ & $H$ & $e^L$ & $C^\\chi$ (primes) & $C^\\chi$ (zeros) & difference & zeros", rows,
    size="\\scriptsize"))

rows = []
for r in dl["scan5"]:
    rows.append(f"${r['alpha']:g}$ & ${r['X_min']:.1f}$--${r['X_max']:.1f}$ & " + " & ".join(
        f"${rm:.3f}$" + (f" ({100 * sf:.1f}\\%)" if sf > 0 else "") for rm, sf in zip(r["rho_min"], r["share_fail"])))
hs = dl["scan5"][0]["hs"]
write("tab_dirscan.tex", table(
    "tab:dirscan",
    f"$L(s,\\chi)$, $\\chi$ modulo $5$ with $\\chi(2)=i$: minimum of $2/C^\\chi_{{L,h}}(t)$ over {dl['scan5'][0]['centres']} centres $10\\le t\\le200$, "
    "$e^L=(5t/2\\pi)^\\alpha$, and in parentheses the share of centres with $C^\\chi\\ge2$ (omitted when it is zero). Prime side, double precision.",
    "cc" + "c" * len(hs), "$\\alpha$ & $e^L$ & " + " & ".join(f"$h={h:g}$" for h in hs), rows))

als = ["0.5", "0.75", "0.9", "1.0", "1.5", "2.0"]
rows = []
for r in dl["dh"]:
    nm = "\\chi" if r["j"] == 1 else "\\bar\\chi"
    rows.append(f"${r['t']:.6f}$ & ${r['h0']:.6f}$ & ${nm}$ & " + " & ".join(f"${r['rho_top'][a]:.3f}$" for a in als))
write("tab_dhcomp.tex", table(
    "tab:dhcomp",
    "The two Euler components at the two lowest off-line pairs $(t,h_0)$ of the Davenport--Heilbronn function: $2/C^\\chi_{L,h_0}(t)$ and "
    "$2/C^{\\bar\\chi}_{L,h_0}(t)$ for $e^L=(5t/2\\pi)^\\alpha$. Prime side, double precision.",
    "ccc" + "c" * len(als), "$t$ & $h_0$ & component & " + " & ".join(f"$\\alpha={float(a):g}$" for a in als), rows))

rows = []
for r in dl["bigq"]:
    rows.append(f"${r['theta']:g}$ & {ti(r['prime_powers'])} & {r['character']} & " + " & ".join(
        f"${rm:.3f}$" + (f" ({100 * sf:.0f}\\%)" if sf > 0 else "") for rm, sf in zip(r["rho_min"], r["share_fail"])))
hs = dl["bigq"][0]["hs"]
for r in dl["bigq"]:
    if r["theta"] >= 0.9:
        assert max(r["share_fail"]) == 0
write("tab_dirbigq.tex", table(
    "tab:dirbigq",
    f"$q=1\\,000\\,003$: minimum of $2/C^\\chi_{{L,h}}(t)$ over {dl['bigq'][0]['centres']} points $|t|\\le10$, $e^L=q^\\theta$, for two odd primitive "
    "characters, and in parentheses the share of points with $C^\\chi\\ge2$ (omitted when it is zero). Prime side, double precision.",
    "ccl" + "c" * len(hs), "$\\theta$ & prime powers & character & " + " & ".join(f"$h={h:g}$" for h in hs), rows))

# ------------------------------------------------------------------ Section 16: height 10^21
cl = psc15.load_json("height21_closure_a0.500.json")
NUM["hN"] = ti(cl["N"])
NUM["hTerms"] = ti(cl["terms"])
NUM["hL"] = f"{cl['L']:.4f}"
NUM["hcalL"] = f"{cl['Lc']:.4f}"
NUM["hPoints"] = ti(cl["rows"][0]["points"])
NUM["hStreamMin"] = f"{cl['stream_seconds'] / 60:.0f}"
NUM["hClosMax"] = sci(max(r["closure_max"] for r in cl["rows"]), 1)
NUM["hClosCoreMax"] = sci(max(r["closure_core_max"] for r in cl["rows"]), 1)
NUM["hPassMin"] = f"{100 * min(r['pass_share'] for r in cl['rows']):.1f}"
NUM["hPassMax"] = f"{100 * max(r['pass_share'] for r in cl['rows']):.1f}"
rat = [r["C_sd"] / r["sd_diag"] for r in cl["rows"]]
NUM["hSdRatioMin"] = f"{min(rat):.4f}"
NUM["hSdRatioMax"] = f"{max(rat):.4f}"
dev = [r["sd_theorem"] / r["sd_diag"] - 1 for r in cl["rows"]]
NUM["hPNTdevMin"] = f"{100 * min(dev):.0f}"
NUM["hPNTdevMax"] = f"{100 * max(dev):.0f}"
mo = psc15.load_json("height21_moments.json")
NUM["cfourstar"] = f"{up(mo['c4_star'], 2):.2f}"
NUM["hT"] = sci(mo["T"], 3)
fr = [r["F_fraction_lower"] for r in mo["rows"]]
NUM["hFmin"] = f"{dn(min(fr), 4):.4f}"
NUM["hFmax"] = f"{dn(max(fr), 4):.4f}"
mrow = {round(r["H"], 3): r for r in mo["rows"]}
rows = []
for r in cl["rows"]:
    m = mrow[round(r["H"], 3)]
    rows.append(f"${r['H']:g}$ & ${r['y']:.2f}$ & ${sci(r['closure_max'], 1)}$ & ${sci(r['closure_core_max'], 1)}$ & "
                f"${r['C_mean']:.5f}$ & ${r['C_sd']:.4f}$ & ${r['sd_diag']:.4f}$ & ${r['sd_theorem']:.4f}$ & "
                f"${r['C_max']:.3f}$ & ${100 * r['pass_share']:.1f}$ & ${dn(100 * m['F_fraction_lower'], 2):.2f}$")
write("tab_h21prime.tex", table(
    "tab:h21prime",
    f"The prime side at $e^L=\\vn{{hN}}$, $L=\\tfrac12\\cL$, $\\cL=\\vn{{hcalL}}$, against the zero side of the window of "
    f"$10^4$ zeros at $1.44\\times10^{{20}}$, on {ti(cl['rows'][0]['points'])} points of step $0.02$: largest difference "
    "of the two sides of \\eqref{eq:A} on the whole grid and at distance $\\ge300$ from its ends; mean, standard deviation and maximum "
    "of $C_{L,H}$ from the primes; $\\sqrt{2A_2}/L$ (Theorem~\\ref{thm:moments}) and $\\sigma(HL)$ \\eqref{eq:sigma}; "
    "share of the points with $C<2$ (in \\%), and the lower bound of Corollary~\\ref{cor:nowindow} for the share of $[T,2T]$, "
    f"$T=2\\pi e^{{2L}}$, where $C\\ge2$ (in \\%; rigorous). Prime side and zero side in double precision.",
    "ccccccccccc", "$H$ & $y$ & diff. & diff. core & mean $C$ & sd $C$ & $\\sqrt{2A_2}/L$ & $\\sigma(HL)$ & $\\max C$ & pass & $|F|/T\\ge$",
    rows, size="\\scriptsize", tabcolsep="3pt"))

zs = psc15.load_json("height21_zero_side.json")
NUM["hInterior"] = ti(zs["interior_zeros"])
NUM["hGrid"] = ti(zs["grid_points"])
NUM["hSpan"] = f"{zs['span']:.1f}"
NUM["hSpacing"] = f"{2 * math.pi / zs['calL']:.5f}"
rows = []
for r in sorted(zs["alpha_needed"], key=lambda r: -r["y"]):
    a = r["alpha_whole"]
    at = r.get("at_alpha_whole", {})
    rows.append(f"${r['h']:.4g}$ & ${r['y']:.2f}$ & ${a:.2f}$ & ${(a - 0.5) * r['y']:.2f}$ & "
                f"${r['alpha_U100_median']:.2f}$ ({r['alpha_U100_min']:.2f}--{r['alpha_U100_max']:.2f}) & "
                f"${r['alpha_U30_median']:.2f}$ ({r['alpha_U30_min']:.2f}--{r['alpha_U30_max']:.2f}) & "
                f"${at.get('sd', float('nan')):.3f}$ & ${at.get('m', float('nan')):.2f}$")
write("tab_h21cost.tex", table(
    "tab:h21cost",
    f"The cost of the criterion at $1.44\\times10^{{20}}$ (zero side, $10^4$ zeros of \\cite{{Odlyzko}}, \\vn{{hGrid}} points of step "
    "$0.005$): the smallest $\\alpha$ of the grid $0.50,0.51,\\dots,1.60$ from which on $C_{\\alpha\\cL,h}<2$ on the whole window, "
    "$(\\alpha-\\frac12)y$, the same for the sub-windows of length $200$ and $60$ (median, and range in parentheses), and at the "
    "$\\alpha$ of the whole window the standard deviation of $C$ and $\\kappa=(\\max C-\\operatorname{mean}C)/\\operatorname{sd}C$. "
    "Numerical observations, not certificates.",
    "cccccccc", "$h$ & $y$ & $\\alpha$ & $(\\alpha-\\frac12)y$ & $\\alpha$, $|I|=200$ & $\\alpha$, $|I|=60$ & sd $C$ & $\\kappa$", rows,
    size="\\scriptsize", tabcolsep="4pt"))
for o in zs["optimal"]:
    key = f"opt{int(round(100 * o['alpha']))}h{int(round(100 * o['h']))}"
    NUM[key + "box"] = f"{100 * o['box_pass_share']:.2f}"
    NUM[key + "opt"] = f"{100 * o['opt_pass_share']:.2f}"
    NUM[key + "gain"] = f"{o['gain_median']:.4f}"
cc = [(r["alpha_whole"] - 0.5) * r["y"] for r in zs["alpha_needed"] if r["y"] >= 4]
NUM["hcCostMin"] = f"{min(cc):.2f}"
NUM["hcCostMax"] = f"{max(cc):.2f}"
byh = {round(r["h"], 6): r for r in zs["alpha_needed"]}
for nm, h in (("A", 0.5), ("B", 0.3), ("C", 0.1)):
    a = byh[h]["alpha_whole"]
    NUM["hAlpha" + nm] = f"{a:.2f}"
    NUM["hX" + nm] = sci(math.exp(a * zs["calL"]), 1)
NUM["hXratioA"] = f"{math.exp(byh[0.5]['alpha_whole'] * zs['calL']) / cl['N']:.0f}"
g05 = [o["gain_median"] for o in zs["optimal"] if o["alpha"] == 0.5]
NUM["hOptGainMin"] = f"{min(g05):.4f}"
NUM["hOptGainMax"] = f"{max(g05):.4f}"
NUM["hOptPts"] = ti(zs["optimal"][0]["points"])

su = psc15.load_json("height21_summary.json")
rows = []
for k, y in enumerate([r["y"] for r in su["E3"]["rows"]]):
    e2, e3, z = su["E2"]["rows"][k], su["E3"]["rows"][k], su["Z21"]["rows"][k]
    rows.append(f"${y:g}$ & ${e2['alpha_median']:.3f}$ ({e2['alpha_min']:.3f}--{e2['alpha_max']:.3f}) & "
                f"${e3['alpha_median']:.3f}$ ({e3['alpha_min']:.3f}--{e3['alpha_max']:.3f}) & ${z['alpha_median']:.3f}$ & "
                f"${e3['c']:.2f}$ & ${z['c']:.2f}$ & ${e3['kappa_median']:.2f}$ & ${z['kappa_median']:.2f}$")
write("tab_h21y.tex", table(
    "tab:h21y",
    f"Equal normalised depth $y=h\\cL$ at three heights: blocks of $9000$ consecutive zeros ({su['E2']['blocks']} blocks of E2, "
    f"$\\cL={su['E2']['calL']:.3f}$; {su['E3']['blocks']} of E3, $\\cL={su['E3']['calL']:.3f}$; the window at $1.44\\times10^{{20}}$, "
    f"$\\cL={su['Z21']['calL']:.3f}$). For each block the smallest $\\alpha$ of the grid $0.500,0.525,\\dots,1.600$ from which on the "
    "block passes ($C<2$ at every point of step $0.01$); median and range over the blocks; $c=(\\alpha-\\frac12)y$ for the medians; "
    "$\\kappa$ as in Table~\\ref{tab:h21cost} (median over the blocks). Z: the window at $1.44\\times10^{20}$ (the zeros number "
    "$10^{21}+1,\\dots,10^{21}+10^4$). Zero side, double precision.",
    "cccccccc", "$y$ & E2 & E3 & Z & $c$ E3 & $c$ Z & $\\kappa$ E3 & $\\kappa$ Z", rows,
    size="\\scriptsize", tabcolsep="4pt"))
cs = [r["c"] for nm in ("E3", "Z21") for r in su[nm]["rows"] if r["y"] >= 4]
NUM["hcMin"] = f"{min(cs):.2f}"
NUM["hcMax"] = f"{max(cs):.2f}"
ks = [r["kappa_median"] for nm in ("E2", "E3", "Z21") for r in su[nm]["rows"]]
NUM["hkMin"] = f"{min(ks):.2f}"
NUM["hkMax"] = f"{max(ks):.2f}"
vr = [v["ratio"] for nm in ("E2", "E3", "Z21") for r in su[nm]["rows"] for v in r["variance"] if v["alpha"] <= 1.0]
NUM["hVarRatioMin"] = f"{min(vr):.3f}"
NUM["hVarRatioMax"] = f"{max(vr):.3f}"
pr = su["price"]
NUM["hLamMin"] = f"{min(q['lam'] for q in pr):.1f}"
NUM["hLamMax"] = f"{max(q['lam'] for q in pr):.1f}"
NUM["hSigBelowMin"] = f"{100 * (1 - max(q['sigma_over_asym'] for q in pr)):.0f}"
NUM["hSigBelowMax"] = f"{100 * (1 - min(q['sigma_over_asym'] for q in pr)):.0f}"
NUM["hcPredMin"] = f"{min(q['c_pred'] for q in pr):.2f}"
NUM["hcPredMax"] = f"{max(q['c_pred'] for q in pr):.2f}"
kw = [r["at_alpha_whole"]["m"] for r in zs["alpha_needed"] if "at_alpha_whole" in r]
NUM["hkWinMin"] = f"{min(kw):.2f}"
NUM["hkWinMax"] = f"{max(kw):.2f}"
md = [abs(v["mean_minus_inv_alpha"]) * v["alpha"] for nm in ("E2", "E3", "Z21") for r in su[nm]["rows"] for v in r["variance"]]
NUM["hMeanDev"] = sci(max(md), 1)


# ------------------------------------------------------------------ Section 17: the certificate at 1.44e20
C21 = os.path.join(psc15.HERE, "cert21")


def c21json(name):
    with open(os.path.join(C21, name)) as fh:
        return json.load(fh)


def primes_log(name):
    """(number of primes, end of range) from a log line 'done primes=... range=[lo,hi)' of cert21_moments."""
    with open(os.path.join(C21, name)) as fh:
        txt = fh.read()
    n = int(txt.split("primes=")[1].split()[0])
    hi = int(txt.split(",")[1].split(")")[0])
    return n, hi


def ceil4(x):
    return math.ceil(x * 1e4 - 1e-9) / 1e4


def off_lo(a):
    """lower end of t0 + [a, b] minus B21, rounded inwards (up) to 0.1"""
    v = math.ceil((1243 + a) * 10 - 1e-9) / 10
    return v


def off_hi(b):
    return math.floor((1243 + b) * 10 + 1e-9) / 10


def fmt_off(v, signed=False):
    s = f"{abs(v):,.1f}".replace(",", "\\,")
    if s.endswith(".0"):
        s = s[:-2]
    if signed:
        return ("-" if v < 0 else "+") + s
    assert v > 0
    return s


lad = {"A": c21json("ladder_L26p76.json"), "B": c21json("ladder_L27p73.json")}
WIN = (538.498 - 1243, 1947.742 - 1243)
n_small = len(psc15.primes_upto(1 << 20))
pw0, hiA = primes_log("log_w0.txt")[0], primes_log("log_w1.txt")[1]
pA = n_small + pw0 + primes_log("log_w1.txt")[0]
pB = pA + primes_log("log_e0.txt")[0] + primes_log("log_e1.txt")[0]
hiB = primes_log("log_e1.txt")[1]
NUM["cAprimes"], NUM["cBprimes"] = ti(pA), ti(pB)
NUM["cAhi"], NUM["cBhi"] = ti(hiA), ti(hiB)
calL = lad["A"]["Lup"]
NUM["cCalL"] = f"{calL:.4f}"
NUM["cEbar"] = f"{up(lad['A']['Ebar'], 2):.2f}"
sel = {}
for nm, d in lad.items():
    rows_ = d["rows"]
    L = d["L"]
    NUM[f"c{nm}jL"] = ti(d["jL"])
    NUM[f"c{nm}L"] = f"{math.floor(L * 1e5) / 1e5:.5f}\\ldots"
    NUM[f"c{nm}alpha"] = f"{L / calL:.4f}"
    NUM[f"c{nm}X"] = sci(math.exp(L), 3)
    NUM[f"c{nm}rungs"] = ti(len(rows_))
    NUM[f"c{nm}nodes"] = ti(sum(r["nodes"] for r in rows_))
    NUM[f"c{nm}sec"] = ti(round(d["seconds"]))
    NUM[f"c{nm}err"] = sci(max(r["errS"] for r in rows_) * 1.05, 1)
    NUM[f"c{nm}slack"] = sci(math.floor(min(r["minslack"] for r in rows_) * 1e8) / 1e8, 1)
    NUM[f"c{nm}far"] = f"{up(max(r['maxFar'] for r in rows_), 3):.3f}"
    NUM[f"c{nm}wterm"] = f"{up(d['wterm'], 5):.5f}"
    wide = [r for r in rows_ if r["a"] <= -5000][-1]
    win = [r for r in rows_ if r["a"] <= WIN[0] and r["b"] >= WIN[1]][-1]
    fin = rows_[-1]
    for key, r in (("wide", wide), ("win", win), ("fin", fin)):
        NUM[f"c{nm}{key}Beta"] = f"{ceil4(0.5 + r['h']):.4f}"
        NUM[f"c{nm}{key}A"] = fmt_off(off_lo(r["a"]), signed=(key == "wide"))
        NUM[f"c{nm}{key}B"] = fmt_off(off_hi(r["b"]))
        NUM[f"c{nm}{key}Rung"] = str(r["i"])
    keep = sorted({1, wide["i"], win["i"], fin["i"]} | {i for i in range(15, len(rows_) + 1, 15)})
    sel[nm] = [r for r in rows_ if r["i"] in keep]
t0f = float(lad["A"]["t0"])
beta_bty = 1 - 1 / (4.896 * math.log(t0f))
NUM["cBTY"] = f"{ceil4(beta_bty):.4f}"
NUM["cRatio"] = f"{math.floor((0.5 - lad['B']['rows'][-1]['h']) * 4.896 * math.log(t0f)):d}"
QRH_ANNOUNCED = 0.875          # the announced (unrefereed) zero-free half-plane Re s > 7/8; used for comparison only
rows = []
for nm, lab in (("A", "1"), ("B", "2")):
    for r in sel[nm]:
        iv = f"[{fmt_off(off_lo(r['a']), signed=True)},\\,{fmt_off(off_hi(r['b']), signed=True)}]"
        rows.append(f"{lab} & ${r['i']}$ & ${r['H']:.6f}$ & ${r['h']:.6f}$ & ${ceil4(0.5 + r['h']):.4f}$ & ${iv}$ & "
                    f"{ti(r['nodes'])} & ${up(r['maxC'], 5):.5f}$ & ${sci(up(r['maxFar'], 4), 1) if r['maxFar'] > 0 else '0'}$ & "
                    f"${sci(math.floor(r['minslack'] * 1e9) / 1e9, 1)}$")
    if nm == "A":
        rows.append("\\midrule")
write("tab_c21.tex", table(
    "tab:c21",
    "The two certified ladders of Theorem~\\ref{thm:cert21} (selected rungs; all rungs in \\texttt{ladder\\_L26p76.json}, "
    "\\texttt{ladder\\_L27p73.json}). Ladder 1: prime powers below $e^L$, $L=\\vn{cAL}$; ladder 2: $L=\\vn{cBL}$. Rung $i$ uses "
    "the kernel at level $h_{i-1}$ and proves that there is no zero with $|\\beta-\\frac12|\\ge h_i$ and $\\gamma-B$ in the interval "
    "shown ($\\beta\\ge\\frac12+h_i$ rounded up in the fifth column); nodes of the rung, largest $\\bar C$ and $\\mathrm{Far}_i$ "
    "at its nodes, and the smallest margin in (L2$'$), i.e. $\\min(s_{i,j}-w^2L^2/6)$.",
    "cccccccccc", "ladder & $i$ & $h_{i-1}$ & $h_i$ & $\\beta\\ge$ & $\\gamma-B$ & nodes & $\\max\\bar C$ & $\\max\\mathrm{Far}$ & margin",
    rows, size="\\scriptsize", tabcolsep="3pt"))

ck = c21json("cert21_checks.json")
NUM["chkTerms"] = ti(ck["direct"]["terms"])
NUM["chkDiff"] = sci(ck["direct"]["max_diff"] * 1.05, 1)
NUM["chkBound"] = sci(ck["direct"]["error_bound"], 1)
NUM["chkZmax"] = sci(max(v["max_abs_diff"] for v in ck["zeros"]["rows"].values()) * 1.05, 1)
NUM["chkZnodes"] = ti(next(iter(ck["zeros"]["rows"].values()))["nodes"])

bi = c21json("binning.json")
assert bi["prime_powers_within_eta"] == 0 and bi["all_program_bins_exact"] and bi["eta"] >= 3.6e-15
NUM["binBoundaries"] = ti(bi["boundaries_checked"])
NUM["binIntegers"] = ti(bi["integers_within_eta"])
co = c21json("cost_window.json")
sqrtT = math.exp(calL / 2)
rows, over, cl_, ch_ = [], [], [], []
for hk in ("0.5", "0.4", "0.36", "0.3"):
    f, c = co["rows"][hk]["fail"], co["rows"][hk]["cert"]
    h = float(hk)
    cf, cc_ = (f["alpha"] - 0.5) * h * calL, (c["alpha"] - 0.5) * h * calL
    cl_.append(cf); ch_.append(cc_)
    law = sqrtT * math.exp(1.6 / h)
    s16 = byh.get(round(h, 6))
    x16 = math.exp(s16["alpha_whole"] * zs["calL"]) if s16 else None
    if x16:
        over.append(100 * (x16 / math.exp(c["L"]) - 1))
    rows.append(f"${hk}$ & ${f['alpha']:.4f}$ & ${sci(math.exp(f['L']), 2)}$ & ${f['t_at_max']:.3f}$ & ${f['maxC_lo']:.5f}$ & "
                f"${c['alpha']:.4f}$ & ${sci(math.exp(c['L']), 2)}$ & ${cf:.3f}$ & ${cc_:.3f}$ & ${sci(law, 1)}$ & "
                + (f"${sci(x16, 1)}$" if x16 else "--"))
r10 = co["rows"]["0.1"]["full_cutoff"]
c10 = (r10["alpha"] - 0.5) * 0.1 * calL
law10 = sqrtT * math.exp(1.6 / 0.1)
rows.append(f"$0.1$ & ${r10['alpha']:.4f}$ & ${sci(math.exp(r10['L']), 2)}$ & ${r10['t_at_max']:.3f}$ & ${r10['maxC_lo']:.3f}$ & "
            f"-- & -- & ${c10:.3f}$ & -- & ${sci(law10, 1)}$ & ${sci(math.exp(byh[0.1]['alpha_whole'] * zs['calL']), 1)}$")
write("tab_c21cost.tex", table(
    "tab:c21cost",
    "The price of the one-line criterion on the interior $[B+598.498,\\,B+1887.742]$ of Odlyzko's window, from the primes: "
    "for each $h$ a cutoff at which the criterion provably fails and one at which it provably certifies the interior (each of the two statements "
    "is rigorous; no monotonicity in the cutoff is claimed). \\emph{Fails}: a cutoff $X=e^L$ at which $C_{L,h}(t)\\ge2$ at the node $t$ shown ($t-B$, and the lower "
    "bound $C_{\\mathrm{lo}}(t)$); \\emph{certifies}: a cutoff at which $C_{\\mathrm{hi}}+w^2L^2/6<2$ at every node of the cover of the interior, "
    "so that, by Corollary~\\ref{cor:oneline}, $\\zeta$ has no pair at $(\\gamma,h)$ for any $\\gamma$ of the interior if no zero is deeper than $h$ "
    "(this does not assert $C_{L,h}<2$ between the nodes; recomputed on the cover in version 16.3). "
    "The two columns $c$ give $c=(\\alpha-\\frac12)h\\cL$ at the cutoff which fails and at the cutoff which certifies: these are two "
    "separate certified statements, not an interval which contains a threshold. Law: $\\sqrt{t_0/2\\pi}\\,e^{1.6/h}$ from "
    "\\eqref{eq:pricelaw}; Sec.~16: the zero-side estimate of Table~\\ref{tab:h21cost}, $\\alpha$ on the grid $0.01\\Z$. "
    "Bisection tolerance $40$ bins of $2^{-13}$ in $L$; $h=0.5,0.4,0.36$ from the primes below $4.2\\times10^{11}$, "
    "$h=0.3$ below $1.1\\times10^{12}$ (\\texttt{cost\\_window.json}).",
    "ccccccccccc", "& \\multicolumn{4}{c}{fails} & \\multicolumn{2}{c}{certifies} & \\multicolumn{2}{c}{$c$} & & \\\\ $h$ & $\\alpha$ & $X$ & $t-B$ & $C_{\\mathrm{lo}}$ & "
    "$\\alpha$ & $X$ & fails & cert. & law & Sec.~16", rows, size="\\scriptsize", tabcolsep="3pt"))
_wd = math.pi / 512
_m = min(2 - co["rows"][k]["cert"]["maxC_hi_cover"] - _wd * _wd * co["rows"][k]["cert"]["L"] ** 2 / 6
         for k in co["rows"] if "cert" in co["rows"][k])
_e = int(math.floor(math.log10(_m)))
NUM["costMargin"] = f"{math.floor(_m / 10 ** _e * 10) / 10:.1f}\\times10^{{{_e}}}"   # rounded down
NUM["costOverMin"] = f"{min(over):.0f}"
NUM["costOverMax"] = f"{max(over):.0f}"
NUM["costcMin"] = f"{math.floor(min(cl_) * 100) / 100:.2f}"
NUM["costcMax"] = f"{math.ceil(max(ch_) * 100) / 100:.2f}"
NUM["costTenC"] = f"{math.floor(r10['maxC_lo'] * 100) / 100:.2f}"
NUM["costTenT"] = f"{r10['t_at_max']:.3f}"
NUM["costTenLaw"] = sci(law10, 1)

ne = psc15.load_json("necessity.json")
rows = []
for r in ne["rows"]:
    rows.append(f"${r['h']:g}$ & ${dn(r['A2_lower'], 4):.4f}$ & ${up(r['c4_upper'], 4):.4f}$ & ${dn(r['share0'], 5):.5f}$ & "
                f"$1/{up(r['inv_share0'], 2):.2f}$ & ${r['c0_down']:.3f}$")
write("tab_c21nec.tex", table(
    "tab:c21nec",
    "The constants of Theorem~\\ref{thm:necessity}: lower bounds for $A_2(h)$ (sum over $n\\le10^7$), upper bounds for $c_4(h)$, "
    "the bound for $\\liminf|F_T|/T$ at $c=0$, and lower bounds for $c_0(h)$ (\\texttt{necessity.py}).",
    "cccccc", "$h$ & $A_2(h)\\ge$ & $c_4(h)\\le$ & bound at $c=0$ & & $c_0(h)\\ge$", rows, size="\\footnotesize"))
sh = [r["share0"] for r in ne["rows"]]
NUM["necShareMin"] = f"{dn(min(sh), 4):.4f}"
NUM["necShareMax"] = f"{dn(max(sh), 4):.4f}"
c0s = [r["c0_down"] for r in ne["rows"]]
NUM["necCzeroMin"] = f"{min(c0s):.3f}"
NUM["necCzeroMax"] = f"{max(c0s):.3f}"
NUM["necGapMin"] = f"{math.floor(1.6 / max(c0s)):d}"
NUM["necGapMax"] = f"{math.ceil(1.6 / min(c0s)):d}"

for key in ("win", "fin"):      # distance from Re s = 1, relative to the announced half-plane (rounded down)
    NUM[f"cQrh{key.capitalize()}"] = f"{math.floor((1 - float(NUM[f'cB{key}Beta'])) / (1 - QRH_ANNOUNCED) * 100) / 100:.2f}"

# limiting failing share p_inf(c, h) of Theorem 17.5: Monte Carlo estimates (limit_model.py); not part of any proof
lm = psc15.load_json("limit_model.json")


def share_fmt(p):
    return f"{p:.3f}" if p >= 0.01 else sci(p, 1)


rows = []
for r in lm["rows"]:
    rows.append(f"${r['h']:g}$ & " + " & ".join(f"${share_fmt(x['share'])}$" for x in r["cells"])
                + f" & ${r['sd']:.3f}$ & ${dn(r['sd_theory'], 3):.3f}$")
write("tab_c21limit.tex", table(
    "tab:c21limit",
    "Monte Carlo estimates of the limiting failing share $p_\\infty(c,h)$ of Theorem~\\ref{thm:everyc} "
    f"(${sci(lm['samples'], 0)}$ samples; \\texttt{{limit\\_model.py}}; not part of any proof). Last columns: the standard "
    "deviation of the sampled $-2Y$ and the lower bound $\\sqrt{2A_2(h)}$ from Table~\\ref{tab:c21nec}.",
    "c" * (len(lm["cs"]) + 3),
    "$h$ & " + " & ".join(f"$c={c:g}$" for c in lm["cs"]) + " & s.d. & $\\sqrt{2A_2}\\ge$", rows, size="\\footnotesize"))
NUM["limSamples"] = sci(lm["samples"], 0)
cell = {(r["h"], x["c"]): x for r in lm["rows"] for x in r["cells"]}
c16 = [100 * cell[(h, 1.6)]["share"] for h in lm["hs"]]
NUM["limSixteenMin"] = f"{min(c16):.2f}"
NUM["limSixteenMax"] = f"{max(c16):.2f}"
c0 = [100 * cell[(h, 0.0)]["share"] for h in lm["hs"]]
NUM["limZeroMin"] = f"{min(c0):.0f}"
NUM["limZeroMax"] = f"{max(c0):.0f}"
NUM["limSeMax"] = sci(max(x["stderr"] for x in cell.values()) * 1.05, 0)
NUM["limFewest"] = ti(min(x["count"] for x in cell.values()))

ctl = psc15.load_json("limit_model_control.json")
assert ctl["samples"] == lm["samples"] and ctl["P0"] == 3000 and ctl["P1"] == 30000
NUM["ctlMaxAbs"] = sci(ctl["max_abs_difference"] * 1.05, 1)
NUM["ctlMaxSig"] = f"{math.ceil(ctl['max_difference_in_se'] * 10) / 10:.1f}"
_k = [abs(r["kappa4_over_sd4"]) for r in ctl["rows"]]
def _one_digit(x, up):
    b = math.floor(math.log10(x))
    a = (math.ceil if up else math.floor)(x / 10 ** b)
    if a == 10:
        a, b = 1, b + 1
    return f"{a}\\times10^{{{b}}}"
NUM["ctlKurtMin"] = _one_digit(min(_k), False)
NUM["ctlKurtMax"] = _one_digit(max(_k), True)
_sh = {round(r["h"], 1): 100 * r["share_gt3000_of_all"] for r in ctl["rows"]}
NUM["ctlShareMin"] = f"{_sh[0.5]:.2f}"
NUM["ctlShareMid"] = f"{_sh[0.4]:.2f}"
NUM["ctlShareMax"] = f"{_sh[0.3]:.2f}"
NUM["limGaussMax"] = f"{math.ceil(100 * max(r['gaussian_variance_share'] for r in lm['rows']) * 10) / 10:.1f}"

# ------------------------------------------------------------------ macros
lines = ["% generated by gen_tex.py from the files in results/ -- do not edit",
         "\\makeatletter",
         "\\newcommand{\\vn}[1]{\\@ifundefined{vn@#1}{\\PackageError{v16}{undefined number #1}{}}{\\csname vn@#1\\endcsname}}",
         "\\makeatother"]
for k in sorted(NUM):
    lines.append(f"\\expandafter\\def\\csname vn@{k}\\endcsname{{{NUM[k]}}}")
write("v16_numbers.tex", "\n".join(lines) + "\n")
for k in sorted(NUM):
    print(f"  {k:20s} {NUM[k]}")
