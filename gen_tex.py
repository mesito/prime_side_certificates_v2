"""gen_tex.py -- every number and table of the v15 sections of the paper, generated from the
result files in results/ (nothing is typed by hand).

Writes, into the directory given as argument (default results/tex/):
    v15_numbers.tex      macros  \\vn{key}
    tab_validA.tex, tab_blockE2.tex, tab_blockE3.tex, tab_blockopt.tex, tab_growth.tex,
    tab_tight.tex, tab_ladder.tex, tab_laddersites.tex, tab_optsites.tex,
    tab_dirclosure.tex, tab_dirscan.tex, tab_dhcomp.tex, tab_dirbigq.tex
Rounding: certified upper bounds are rounded up, certified lower bounds (slacks) down;
double-precision observations are rounded to nearest.

Usage:  python gen_tex.py [outdir]
"""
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
    Zb = psc15.load_block(name)                     # same count as in block_scan.scan (growth part)
    zr = Zb - Zb[0]
    inner = int(np.searchsorted(zr, math.floor((zr[-1] - 1000.0) / 0.01) * 0.01)
                - np.searchsorted(zr, math.ceil(1000.0 / 0.01) * 0.01))
    rows.append("\\quad blocks & " + " & ".join(str(inner // N) for N in Ns))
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

# ------------------------------------------------------------------ macros
lines = ["% generated by gen_tex.py from the files in results/ -- do not edit",
         "\\makeatletter",
         "\\newcommand{\\vn}[1]{\\@ifundefined{vn@#1}{\\PackageError{v15}{undefined number #1}{}}{\\csname vn@#1\\endcsname}}",
         "\\makeatother"]
for k in sorted(NUM):
    lines.append(f"\\expandafter\\def\\csname vn@{k}\\endcsname{{{NUM[k]}}}")
write("v15_numbers.tex", "\n".join(lines) + "\n")
for k in sorted(NUM):
    print(f"  {k:20s} {NUM[k]}")
