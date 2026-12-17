# Prime-side certificates, v16.2: code of Sections 12–17

Companion code of the paper

> M. Ismail, *Prime-side certificates against off-line zeros of the Riemann zeta function:
> sign-structured test functions in the Weil explicit formula* (version 16.2, 17 December 2026).

This repository holds the scripts and result files of Sections 12–17: *Optimal certificates* (12),
*The box kernel: an exact prime side and a one-line criterion* (13), *An unconditional ladder in depth* (14,
with the two-sided ladder of Subsection 14.4), *Dirichlet L-functions and the de Bruijn–Newman constant* (15),
*The criterion at height 1.44·10^20 and the price of a whole range* (16) and, new in v16,
*A certificate at height 1.44·10^20 from the primes* (17).
The scripts of Sections 2–11 are in the repository `mesito/prime_side_certificates` (release `v13`).

This README replaces `README_v15.md`, `run_all.py` replaces `run_all_v15.py` and `requirements.txt` replaces
`requirements_v15.txt`; the old files are kept unchanged. `psc15.py` (shared definitions) is unchanged since v15.

## What is proved by computer, and what is only measured

| part | arithmetic | status |
|---|---|---|
| `ladder_constants.py`, `ladder_certify.py` | Arb (python-flint, 80 bits), exact rationals | **certified**: hypotheses (L1)–(L3) of Theorem 14.2, hence Theorem 14.3 |
| `cert21/` (`cert21_certify.py` with `cert21_segments.py`, `cert21_moments.c`, `cert21_lib.py`, `cert21_eval.c`, `cert21_run.py`, `cert21_ladder.py`) | Arb constants, 128-bit fixed-point phases, double-word sums, double precision with proved error bounds (Proposition 17.3) | **certified**: hypotheses (L1′)–(L3′) of Theorem 14.8, hence Theorem 17.1 |
| `cert21/cert21_cost.py`, `cert21/cert21_cost_run.py` | as above | **certified**, for each depth: one cutoff at which the criterion fails on the window and one at which it holds (Table 24). Not a proved bracket of the smallest sufficient cutoff: C_{L,h}(t) is not monotone in L |
| `necessity.py` | double precision, margins in the unfavourable direction | constants of Theorem 17.4 (Table 25) |
| `limit_model.py` | double precision, Monte Carlo with a fixed seed | estimates of the limiting failing share p_∞(c, h) of Theorem 17.5 (Table 26); **not part of any proof** |
| `limit_model_control.py` with `limit_model_control.c` | double precision, paired Monte Carlo with fixed seeds | control of the Gaussian replacement in `limit_model.py`; **not part of any proof** |
| `height21_moments.py` | exact sums in double precision with margin 1e-6, E_A in Arb | explicit bounds of Theorem 16.1 / Corollary 16.4 |
| `cert21/cert21_checks.py` | Arb direct sum; zero side in double precision | checks of the evaluator; not part of any proof |
| `validate_identity.py`, `optimal_checks.py` | double precision | checks of Theorem 13.2, Lemma 13.3, Propositions 12.7, 12.9 |
| `block_scan.py`, `sites.py`, `dirichlet_L.py`, `height21_prime.py`, `height21_closure.py`, `height21_zero_side.py`, `height21_blocks.py`, `height21_summary.py` | double precision | numerical observations; not certificates |

**Theorem 14.3.** ζ has no zero ρ with |Re ρ − 1/2| ≥ 0.1 and 0 < Im ρ ≤ 10 073.54
(prime powers below e¹¹, Bellotti–Wong counting constants, 39 229 nodes, 18 levels).

**Theorem 17.1.** With B = 144 176 897 509 546 973 000, ζ has no zero β + iγ with
β ≥ 0.9288 and B − 4 237 ≤ γ ≤ B + 6 723; β ≥ 0.8093 and B + 522.7 ≤ γ ≤ B + 1 955.5 (an interval containing
Odlyzko's window of 10⁴ zeros); β ≥ 0.7911 and B + 802.7 ≤ γ ≤ B + 1 675.5; and none with 1 − β in place of β.
Prime powers below e^L, L = 227 133.5 · 2⁻¹³ = 27.726… (1.1·10¹²), two-sided ladder of 75 rungs, 17.8·10⁶ node
evaluations. A second ladder from the primes below 4.2·10¹¹ (L = 26.763…, 90 rungs) gives β < 0.8677 on the window.
Neither ladder uses a value of ζ or a zero of ζ.

Both theorems use the Weil explicit formula, the non-vanishing of ζ on Re s = 0, 1, and the zero-counting bound
of Bellotti–Wong. The proofs are computer-assisted: they assume the correctness of Arb, of IEEE-754 double
precision with rounding to nearest, of the compiler and of the hardware.

## Files

| script | paper | output |
|---|---|---|
| `psc15.py` | shared definitions: kernel k_H, coefficients a_n(H), prime side (33), NUFFT of the prime powers, loaders | – |
| `ladder_constants.py` | constants G*, TV(r), sup\|r\|, E_A(H), V_H(1/2), V*_H (Theorem 13.2, Lemma 14.1) | `results/ladder_constants_L11.json` |
| `ladder_certify.py` | Theorems 14.2/14.3: planning (double), certification (Arb), exact coverage | `results/ladder_L11_bw.json`, `..._nodes.npz`; `--counting ismail --Tb 10130`: `ladder_L11_ismail.*` |
| `validate_identity.py` | Theorem 13.2 against zeros; (F2)–(F4) on random parameters | `results/validate_identity.json` |
| `optimal_checks.py` | Propositions 12.7, 12.9 | `results/optimal_checks.json` |
| `block_scan.py E2\|E3` | the criterion on whole blocks (Tables 8–12) | `results/block_scan_E2.json`, `..._E3.json` |
| `sites.py` | hardest nodes of the ladder (Table 14) | `results/sites.json` |
| `dirichlet_L.py` | Section 15 (Tables 16–19) | `results/dirichlet_L.json` |
| `height21.py` | Section 16: loader of `zeros4`, σ²(λ), the sums A₂ | – |
| `height21_prime.py 0.5 P 2` | prime powers below √(T/2π) at 1.44e20, NUFFT with double-word phases (`ddphase.py`) | `results/height21_prime_a0.500_part{0,1}of2.npz` |
| `height21_closure.py 0.5 2` | Table 20 | `results/height21_closure_a0.500.json`, `..._C.npz` |
| `height21_moments.py` | Theorem 16.1, Corollary 16.4 at T = 2πe^{2L} | `results/height21_moments.json` |
| `height21_zero_side.py` | Table 21 | `results/height21_zero_side.json` |
| `height21_blocks.py E2\|E3\|Z21`, `height21_summary.py` | Table 22 | `results/height21_blocks_*.npz`, `results/height21_summary.json` |
| `plot_height21.py` | Figure 2 | `results/fig_height21.pdf` |
| `lanes_h21.sh` | the Section 16 runs in two lanes on two cores | `results/log_h21_*.txt` |
| `cert21/cert21_segments.py` | Arb constants per segment of integers: frac(t0 log B/2π), t0/(2πB), t0/(4πB²) in 128-bit fixed point, log B in double-word | `cert21/*.seg`, `.seg.bq`, `.seg.trig` |
| `cert21/cert21_moments.c` | segmented sieve and binned moments M_{j,k} = Σ w e^{iφ} d̂^k, k ≤ 14, bins 2⁻¹³ | `cert21/*_w0.mom`, … with logs `log_*.txt` |
| `cert21/cert21_lib.py` | primes < 2^20 and prime powers in Arb, twiddle factors, combination, Taylor coefficients ĝ_a, bounds Ṽ_k of V⁻_H | – |
| `cert21/cert21_eval.c` | one FFT of length 2^22 per power of τ̂, error bound ε_C (Higham Thm 24.2) | – |
| `cert21/cert21_run.py` | Proposition 17.3: S̃(τ_m) and ε | – |
| `cert21/cert21_ladder.py`, `cert21/cert21_certify.py` | Theorem 14.8 / 17.1: (L1′)–(L3′), Lemma 14.7 | `cert21/ladder_L26p76.json`, `cert21/ladder_L27p73.json` (+ `.log`) |
| `cert21/cert21_cost.py`, `cert21/cert21_cost_run.py` | Table 24: per depth, a cutoff at which C_lo ≥ 2 at a node of the interior (fails) and one at which C_hi + w²L²/6 < 2 at every node of the cover of the interior (certifies: no pair at depth h at any ordinate of the interior if no zero is deeper, by Corollary 13.4; not C < 2 between nodes) | `cert21/cost_window.json` |
| `cert21/cert21_binning.py` | Proposition 17.3(a): every bin boundary (j+½)2⁻¹³ with 2 ≤ e^b ≤ 1.1e12 checked in Arb; no prime power lies within 4e-15 of one, so both programs put every prime power in its exact bin; about 1 s | `cert21/binning.json` |
| `cert21/cert21_checks.py` | checks of Section 17.3 (Arb direct sum; Odlyzko's zeros) | `cert21/cert21_checks.json` |
| `cert21/cert21_pipeline.py [step ...] [--force]` | the whole chain of Section 17 (compile, segments, moments, small, combine, twiddle, ladder1, ladder2, cost, binning, checks); a step is recomputed when an output is missing or older than an input, every step with `--force` | all of the above |
| `cert21/MANIFEST_intermediate.sha256` | SHA-256 of the intermediate files of the paper's run (not in the repository, ~0.5 GB) | – |
| `necessity.py` | Theorem 17.4 (Table 25) | `results/necessity.json` |
| `limit_model.py` | Monte Carlo estimate of p_∞(c, h) = Prob[−2Y + log(1+U) ≥ 2c/h] of Theorem 17.5 (Table 26), 2·10⁶ samples, about 50 s | `results/limit_model.json` |
| `limit_model_control.py` | control of Table 26: on 2·10⁶ common samples, the primes < 30000 sampled against the primes < 3000 sampled, the Gaussian remainder and U integrated out; variance shares and the fourth cumulant of the replaced part; compiles `limit_model_control.c` (gcc, OpenMP), about 4 min on two cores | `results/limit_model_control.json` |
| `plot_cert21.py` | Figure 3 | `results/fig_cert21.pdf` |
| `gen_tex.py [outdir]` | every number (`\vn{...}`) and table of Sections 12–17 from the result files | `results/tex/*.tex` |
| `check_sync.py MANUSCRIPT.tex [--regen]`, `check_sync.py --self` | checks that the manuscript prints exactly the numbers and tables of `gen_tex.py`; the manuscript is not in this repository, and `--self` checks without it that `results/tex/` is what `gen_tex.py` makes from the result files; no data file needed | exit status |
| `run_all.py [certified\|height21\|cert21\|tex] [--force]` | runs the chain; `--force` is passed to `cert21_pipeline.py` | – |

## Data

The certified computations need **no data file**. The double-precision scripts read zero lists from `data/`
(or from the folder in the environment variable `PSC15_DATA`); see `data/README.txt`:
`zeros6.npz` (Odlyzko, first 2 001 052 zeros), `lmfdb_zeros_parsed.npy` (block E2), `zeros_E3.npy` (block E3),
`zeros4.gz` (Odlyzko's table `zeros4`, 10⁴ zeros at 1.44·10²⁰, not certified; Sections 16 and 17, checks only).

## How to run

```
python run_all.py certified          # Theorem 14.3: about 2.5 minutes, no data
python run_all.py height21           # Section 16: about 75 minutes on two cores
python run_all.py cert21 --force     # Section 17: several hours on two cores, ~0.5 GB of intermediate files
python run_all.py tex                # numbers and tables from the result files (no data file needed)
python check_sync.py --self          # results/tex/ against the result files
python check_sync.py prime_side_certificate_v16_3.tex   # the manuscript (not in this repository) against gen_tex.py
```

Section 17 step by step (in `cert21/`):

```
python cert21_pipeline.py compile    # gcc -O3 -march=native -ffp-contract=off
python cert21_pipeline.py segments   # 2^20 .. 4.2e11 (full.seg) and 4.2e11 .. 1.1e12 (ext.seg)
python cert21_pipeline.py moments    # two workers per range (about 30 + 75 minutes on two cores)
python cert21_pipeline.py small combine twiddle
python cert21_pipeline.py ladder1    # Theorem 17.1, first ladder  (about 22 minutes)
python cert21_pipeline.py ladder2    # Theorem 17.1, second ladder (about 11 minutes)
python cert21_pipeline.py cost binning checks
```

The result files of the paper's run are shipped, so without `--force` the pipeline skips every step whose
outputs exist and are newer than its inputs (it prints `skip: ...`). An independent repetition should use
`python cert21_pipeline.py --force` (or `python run_all.py cert21 --force`).

`-ffp-contract=off` is required: the error bounds assume that no multiplication and addition are fused except
in the explicit `fma` calls of the double-word routines.

## How the certificate at 1.44·10²⁰ works (Theorem 14.8, Proposition 17.3)

1. Moments. For every prime p in a segment [B_s, B_s + S) the phase t0 log p/2π mod 1 is
   F0 + F1·k − F2·k² + Q(k/B_s) (128-bit fixed point, Arb constants; Q in double-word arithmetic), the bin is
   j = round(log p/2⁻¹³) and d̂ = (log p − j2⁻¹³)/2⁻¹⁴ ∈ [−1, 1]; the program accumulates
   M_{j,k} = Σ (log p/√p) e^{iφ} d̂^k, k ≤ 14, with an error ≤ 1e-12·W_j + 4u|M| per bin.
2. Evaluation. S(τ_m) = Re Σ_{b≤10} (iτ̂)^b/b! Σ_j e^{2πimj/2^22} Σ_{a≤4} ĝ_a(j) M_{j,a+b} + R (Lemma 17.2), one FFT per b,
   total error ε = ε_C + ε_M + ε_G + ε_T ≤ 2.8e-6 (Proposition 17.3).
3. Rung i at level H = h_{i−1}: C̄ = [log((t0+τ_M)/2π) + E_A/(t0−τ_M) + 4V_H(1/2)/(t0−τ_M)²]/L − (2/L)(S̃ − ε),
   Far_i from Lemma 14.7 with Arb bounds Ṽ_k of V⁻_H = V_H − 2/L, η_i the largest step on the grid 1e-6 with
   2 − (2/3)η_i L − Far_i − C̄ > w²L²/6 (checked with margin 1e-9), nodes τ_m = mπ/256 covering t0 + [a_i, b_i].

## Changes in v16.3 (after an external review of v16.2)

* `cert21/cert21_cost.py`, `cert21/cert21_cost_run.py`: the certification of Table 24 is checked at the nodes
  ⌊a/δ⌋ ≤ m ≤ ⌈b/δ⌉ (the cover of the interior t0 + [a, b]), not only at the nodes inside it, which left
  [a, a + 0.00304] farther than w = π/512 from every node; `cost_window.json` recomputed (new fields
  `maxC_hi_cover`, `nodes_cover`). The wording now says what is proved: exclusion of a pair at depth h at every
  ordinate of the interior if no zero is deeper, not C < 2 between the nodes.
* `cert21/cert21_binning.py` (new) with `cert21/binning.json`: certifies the bin assignment of Proposition 17.3(a)
  (221 456 boundaries; 79 integers within 4e-15 of one; none a prime power).
* `cert21/cert21_pipeline.py`: make-like dependencies, `--force`, new step `binning`; `run_all.py` passes `--force`.
* `check_sync.py`: `--self`; a clear message without a manuscript; `gen_tex.py` needs no data file (the block
  counts of Table 18 are now stored in `results/block_scan_E2.json`, `results/block_scan_E3.json` as
  `growth.inner_zeros`, `growth.blocks`, added in v16.3 by the formula of `block_scan.py` from the same zeros).
* `gen_tex.py`: Table 24 caption and headings; the numbers of the binning check.

## Changes in v16.2 (after two external reviews of v16.1)

Code (no certified number changed; nothing was re-run except the new control):

* `limit_model_control.py`, `limit_model_control.c` (new) with `results/limit_model_control.json`: the systematic
  error of the Gaussian replacement behind Table 26, measured on paired samples (largest difference 1.5e-4,
  at most 1.8 standard errors of the paired difference in the 15 cells). `run_all.py cert21` runs it.
* `gen_tex.py`: Table 24 prints c at the failing and at the holding cutoff in two columns (v16.1 printed them as a
  half-open interval, which suggested a threshold in between; no monotonicity in the cutoff is claimed); the
  macros `ctl*` of the control.
* `cert21/cert21_eval.c`: comment only. The relative error of the computed factor τ̂^b/b! is ≤ 2.36·b·u, not
  (b+1)u as the comment and the text of v16.1 said (τ̂ carries 1.352u: the rounding of π and one product; then b
  roundings). The bound in the code, 40u·Σ|terms|, covers it: 23.6u + 1u + 10.1u < 40u. The binary and every
  result are unchanged.

Paper:

* Lemma 14.1 is stated for T′ ≥ 2π (v16.1: T′ ≥ e). The proof uses log(T′/2π) ≥ 0; for e ≤ T′ < 2π the stated
  inequality fails (T′ = e, t = 2). Every use has T′ ≥ 14.
* Proposition 17.3(d): the rounding count above.
* Section 10.6: Cap_a is more than 300 times below the slack in every row of Table 6 (smallest ratio 338), not
  "four orders" below.
* Section 17.7: the law X = √(T/2π)·e^{c/h} for windows of bounded length is called empirical.
* Lemma 17.8, Lemma 17.9, Theorem 17.10(b), Corollary 17.11: finitely many zeros to the right of ½ + h′ are
  allowed (their residues are O(e^{L/2}/(LT²))). The threshold depth of the uniform law is Θ_∞ − ½, where
  Θ_∞ = lim_R sup{Re ρ : Im ρ ≥ R}, for every α in (½, 2); the law at every depth is equivalent to
  "for every h > 0 only finitely many zeros have |Re ρ − ½| ≥ h".
* Remark 17.12(4): under RH the prime sum is O((log T)^{1−2h+δ}) (v16.1: 1−h+δ), from two lengths a·log log T and
  λa·log log T with λ → 1; this is the exponent of the classical bound for ζ′/ζ(σ+it).
* Literature: Bohr–Jessen, Jessen–Wintner, Ihara, Ihara–Matsumoto for the random model; Chirre–Gonçalves for the
  conditional bound of ζ′/ζ; the size of the verification of Hiary–Ireland–Kyi (1,399,910 zeros near 10²⁸).

## Changes in v16.1 (after three external reviews of v16)

Code:

* `cert21/cert21_ladder.py`: TV(r) and sup|r| (the constants of E_A) are now taken on [0, ⌈L⌉] instead of the fixed
  interval [0, 27]. In v16 the second ladder (L = 27.726…) and the two cutoffs at h = 0.3 of Table 24 (L ≈ 27.4)
  used [0, 27], which does not contain L. Both were re-run with [0, 28]: every number of `ladder_L27p73.json`
  (75 rungs, all slacks, all C̄) and of the h = 0.3 rows of `cost_window.json` is reproduced bit for bit; only the
  timing fields differ (TV(r) changes by 1.3e-3, E_A/t by 1e-23, below the resolution of the double-precision C̄).
  The first ladder (L = 26.763…) and the other rows of Table 24 were covered by [0, 27] already.
* `limit_model.py` (new) with `results/limit_model.json`; `gen_tex.py` writes `tab_c21limit.tex` (Table 26) and the
  comparison numbers against a zero-free half-plane Re s > 7/8 (announced, unrefereed; not used in any proof).
* `necessity.py`: the docstring and the note of the result file now name Theorem 17.4 (the numbers are unchanged).
* `cert21/cert21_cost_run.py`, `gen_tex.py`: wording of Table 24 (see the table above); the column heading of
  Table 22 no longer calls the window at 1.44·10²⁰ "10²¹" (10²¹ is the index of its zeros, not their height).

Paper (the corresponding statements; nothing certified changed):

* Theorem 17.5 (new): for fixed depth h and constant c the share of [T, 2T] on which the one-line criterion fails
  with the cutoff √(T/2π)·e^{c/h} converges to p_∞(c, h) > 0; Corollary 17.6: the constant c of the law must tend to
  infinity on dyadic ranges. Theorem 17.4 (explicit constants) is kept.
* Theorem 17.10 and Corollary 17.11 (new, replacing Proposition 17.5 of v16, whose hypothesis could not hold):
  with cutoffs (T/2π)^α, 1/2 < α < 2, a uniform law is equivalent to a quasi-Riemann hypothesis.
* Proposition 17.3: the constants in the text are those of the code (|d̂| ≤ 1 + 1e-12; W̃ = (1 + 1e-10)·W°).
* Lemma 5.2 and Corollary 16.5: one clarifying sentence each (the statements and the code were correct).

Not done: Theorem 17.1 has not been replayed from this package by an independent party (the intermediate files,
about 0.5 GB, have to be recomputed: `python run_all.py cert21`, several hours).

## Versions

The results were produced with Python 3.13, numpy 2.5, scipy 1.18, matplotlib 3.11, python-flint 0.9,
finufft 2.6, gcc 13.3 (x86-64), on two cores.
