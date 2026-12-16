# Prime-side certificates, v15: code of Sections 12–15

Companion code of the paper

> M. Ismail, *Prime-side certificates against off-line zeros of the Riemann zeta function:
> sign-structured test functions in the Weil explicit formula* (version 15, 15 December 2026).

This folder holds the scripts and result files of the sections added in v15
(Section 12 *Optimal certificates*, Section 13 *The box kernel: an exact prime side and a
one-line criterion*, Section 14 *An unconditional ladder in depth*, Section 15 *Dirichlet
L-functions and the de Bruijn–Newman constant*). The scripts of Sections 2–11 (v14) are
unchanged and are not repeated here.

## What is proved by computer, and what is only measured

| part | arithmetic | status |
|---|---|---|
| `ladder_constants.py`, `ladder_certify.py` | Arb ball arithmetic (python-flint, 80 bits) and exact rationals | **certified**: verifies hypotheses (L1)–(L3) of Theorem 14.2 and thereby Theorem 14.3 |
| `validate_identity.py`, `optimal_checks.py` | double precision | checks of Theorem 13.2, Lemma 13.3, Propositions 12.7, 12.9; not part of any proof |
| `block_scan.py`, `sites.py`, `dirichlet_L.py` | double precision | numerical observations (Sections 13.4, 14.3, 15.2); not certificates |

**Theorem 14.3.** ζ has no zero ρ with |Re ρ − 1/2| ≥ 0.1 and 0 < Im ρ ≤ 10 073.54.
The run uses the prime powers n < e¹¹ (6 139 prime powers, largest 59 863), the zero-counting
bound of Bellotti–Wong, 39 229 nodes and 18 levels. It uses no value of ζ and no zero of ζ.

## Files

| script | paper | output in `results/` |
|---|---|---|
| `psc15.py` | notation of Sections 12–15: kernel k_H, coefficients a_n(H), prime side (33), NUFFT of the prime powers, data loaders | – |
| `ladder_constants.py` | constants G*, TV(r), sup\|r\|, E_A(H), V_H(1/2), V*_H (Theorem 13.2, Lemma 14.1) | `ladder_constants_L11.json` |
| `ladder_certify.py` | Theorem 14.2 / 14.3: planning (double precision, not trusted), certification (Arb), exact coverage check | `ladder_L11_bw.json`, `ladder_L11_bw_nodes.npz`; with `--counting ismail --Tb 10130`: `ladder_L11_ismail.*` (Remark 14.4) |
| `validate_identity.py` | Theorem 13.2 zero side vs prime side; (F2)–(F4) on random parameters (Table 7) | `validate_identity.json` |
| `optimal_checks.py` | closed forms of Proposition 12.9; optimal kernel vs box kernel (Table 15) | `optimal_checks.json` |
| `block_scan.py E2\|E3` | the criterion C < 2 on whole blocks, optimal kernel at failing sites, growth law, tight pairs (Tables 8–12) | `block_scan_E2.json`, `block_scan_E3.json` |
| `sites.py` | hardest nodes of the ladder (Table 14); zeros around failing sites of E2 | `sites.json` |
| `dirichlet_L.py` | Proposition 15.1: closure for q = 5, 13; scan for q = 5; Euler components at Davenport–Heilbronn zeros; q = 1 000 003 (Tables 16–19) | `dirichlet_L.json` |
| `gen_tex.py [outdir]` | every number (`\vn{...}` macros) and every table of Sections 12–15, generated from `results/` | `results/tex/*.tex` |
| `run_all_v15.py [certified]` | runs the chain in order | – |

## Requirements

Python ≥ 3.10 with `numpy`, `scipy`, `python-flint`, `finufft` (`requirements_v15.txt`).
The results in `results/` were produced with Python 3.13, numpy 2.5, scipy 1.18,
python-flint 0.9, finufft 2.6 on two cores.

## Data

The certified ladder needs **no data file**: it builds the prime powers below e¹¹ itself.

The double-precision scripts read zero lists from `data/` (or from the folder named in the
environment variable `PSC15_DATA`):

| file | content | used by |
|---|---|---|
| `zeros6.npz` | the first 2 001 052 zeros of ζ (A. M. Odlyzko's table `zeros6`), packed as in the repository `Speiser_Lehmer_identity_v2` (`data/zeros6.npz`) | `validate_identity.py`, `optimal_checks.py`, `sites.py` |
| `lmfdb_zeros_parsed.npy` | block E2: 772 719 consecutive zeros, 8 436 146 000 < γ < 8 436 377 000 (LMFDB, D. J. Platt) | `block_scan.py E2`, `sites.py` |
| `zeros_E3.npy` | block E3: 2 000 000 consecutive zeros from γ = 30 609 482 655.05 (LMFDB) | `block_scan.py E3` |

These are the same files as in the v14 scripts and in the companion repositories of the
author; they are not duplicated here.

## How to run

```
python run_all_v15.py certified     # Theorem 14.3 only: about 2.5 minutes, no data
python run_all_v15.py               # everything: about 25 minutes on two cores
python gen_tex.py                   # regenerate the numbers and tables of the paper
```

Single steps:

```
python ladder_constants.py 11
python ladder_certify.py --counting bw --Tb 10200 --L 11 --procs 2
python ladder_certify.py --counting ismail --Tb 10130
python validate_identity.py
python block_scan.py E2
python block_scan.py E3
python optimal_checks.py
python sites.py
python dirichlet_L.py
```

`ladder_certify.py` prints `CERTIFIED: ...` and writes `"certified": true` only if every
hypothesis of Theorem 14.2 has been verified; otherwise it stops with an error naming the
level and the node.

## How the certification works (Theorem 14.2)

For levels 1/2 = h_0 > h_1 > … > h_18 = 0.1 and ends Ê_1 ≥ … ≥ Ê_18:

1. for every node t_j = 14 + k/50 (an exact rational) and every level, the prime sum
   Σ a_n(h_{i−1}) cos(t_j log n) is enclosed in Arb, and
   C̄ = upper end of [log(t/2π) + E_A/t + 4V_H(1/2)/t²]/L − (2/L)·(prime sum)   (Theorem 13.2);
2. Far = (2V*_H/L)·B(t_j, Ê_{i−1}) from the zero-counting bound (Lemma 14.1; Far = 0 at level 1);
3. slack s = 2 − (2/3)η_i L − Far − C̄ must be positive; width w < √(6s)/L (also w ≤ π/2L);
4. the intervals [t_j − w, t_j + w] must cover [14, Ê_i] (exact rational arithmetic).

All constants written to `ladder_constants_L11.json` are upper bounds (outward rounding).

## Result files and the paper

Every number of Sections 12–15 of the paper is a macro generated by `gen_tex.py` from the
JSON files in `results/`; the tables are generated in the same way. Changing a result file
and running `gen_tex.py` changes the paper accordingly.
