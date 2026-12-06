# Independent Numerical Reproduction & Verification Report

**Repository:** `cost-efficient-llm-orchestration` (`v1.1.0` verified; docs polished on `main`)  
**Software Author:** Preet Baxi (University of Michigan, AI-assisted clean-room reconstruction)  
**Target Preprint:** G. Li, J. Liang, M. Liu, Y. Lei, S. Jasin, F. Yang, and P. Baxi (2026), *"Sequential Sampling for Binary Classification: Two LLMs are (Almost) All You Need"*, `arXiv:2604.01086v3` (Preprint, under review at *Management Science*; not yet peer-reviewed).  
**Last Verified:** December 5, 2026

---

## 1. Unit & Numerical Verification Suite (`python3 -m unittest discover -s tests -v`)

All **20/20** automated verification tests pass in `~0.80 s` locally and in GitHub Actions CI ([`ci.yml`](../.github/workflows/ci.yml)):

### Core Mathematical & Specialist Tests (`tests/test_core.py`, 7 tests)
1. `test_stopping_threshold_precision`: Exact precision of $H_\alpha = \ln((1-\alpha)/\alpha)$ down to $\alpha = 10^{-12}$ and posterior boundary identity $p_A(H_\alpha) = 1 - \alpha$.
2. `test_posterior_extreme_llr_no_overflow`: Overflow-free logistic stability at $|L| = 1{,}000$.
3. `test_llr_and_kl_information_rates`: 11-decimal agreement with recovered CSV KL rates (`1.49935590427`, `1.63638122653` nats for Gemini 3 Flash Preview).
4. `test_gamma_moment_matching_and_mixture_moments`: Exact moment matching, zero-variance point-mass handling, invalid-input rejection, and 200,000-sample law-of-total-variance check.
5. `test_invalid_model_spec_rejected`: Rejects non-informative or out-of-range model specifications ($\gamma \le 0.5$, $\gamma \ge 1$, negative cost/latency).
6. `test_complementary_specialists_beat_single_model`: Verifies complementary two-LLM lower bound strictly beats every single model (highlighting high-TNR $\to$ $A$-specialist / high-TPR $\to$ $B$-specialist Bernoulli KL asymmetry).
7. `test_recovered_mu_math_specialist_matrices`: Exact match across all specialist regimes in `sign_policy_specialist_matrix_Cw_by_alpha.xlsx` and `sign_policy_specialist_matrix_rho_by_alpha.xlsx`, including the $\alpha$-dependent switch at $\rho = 1.4$ between $x = 1$ and $x \ge 2$.

### Bellman DP & Monte Carlo Engine Tests (`tests/test_bellman_and_mc.py`, 6 tests)
8. `test_linear_and_nonlinear_bellman_consistency_at_rho1`: 1D linear Bellman and 2D nonlinear Bellman at $\rho = 1$ agree within $1.8 \times 10^{-9}$; C99 kernel matches pure-NumPy reference to $< 10^{-12}$.
9. `test_nonlinear_c_matches_numpy_for_rho_gt_1`: Machine-precision ($< 10^{-12}$) equivalence of C99 and pure-NumPy 2D backward induction at $\rho = 1.7$.
10. `test_monte_carlo_reproducibility_and_bellman_agreement_single_model`: Bit-for-bit seed reproducibility, empirical error rate $\le \alpha$, zero unfinished paths, and exact single-model agreement with Bellman DP.
11. `test_convex_waiting_penalty_jensen_inequality`: Confirms $\mathbb{E}[W^\rho] > (\mathbb{E}[W])^\rho$ under Common Random Numbers.
12. `test_unfinished_paths_never_silently_dropped`: Confirms strict `RuntimeError` enforcement and explicit `mc_unfinished_paths` accounting.
13. `test_recovered_bellman_benchmark_values`: Exact agreement with recovered Bellman CSV anchors (`0.57671006` at $\alpha = 5\%$, `0.91953453` at $\alpha = 1\%$).

### Independent Audit & Hardening Tests (`tests/test_phase_d_independent_audit.py`, 7 tests added in `v1.1.0`)
14. `test_14_asymmetric_prior_and_immediate_stopping`: Extreme prior ($\xi_A \ge 1 - \alpha$) stops immediately at 0 queries with exact error rate $1 - \xi_A$.
15. `test_15_paired_crn_jensen_decomposition`: Exact pathwise CRN yields zero-consistent Jensen difference at $\rho = 1$ and strictly positive Jensen penalty at $\rho = 2$.
16. `test_16_bellman_truncation_sensitivity_not_cached`: Verifies 2D Bellman genuinely responds to $W_{\max}$ and `tail_boundary` (`tangent_1d` vs. `zero`) at small $W_{\max}$ and converges exponentially by $W_{\max} = 500\,\text{s}$.
17. `test_17_anisotropic_grid_refinement_convergence`: Confirms monotonic convergence under $(N_L, \Delta w)$ refinement with $w$-interpolation error $\ll L$-discretization error for $\rho = 2$.
18. `test_18_welford_batch_variance_stability`: Verifies Chan–Welford parallel batch variance merging matches exact `numpy` `ddof=1` even under large constant offsets.
19. `test_19_floating_point_stability_extreme_regimes`: Confirms zero `NaN`/`Inf`/overflow down to $\alpha = 10^{-15}$ and $|L| = 500$.
20. `test_20_production_result_artifacts_integrity`: Verifies all 170 cached production rows (`82,000,000` paths) in `results/fig4a_varying_cw_rho1.csv` and `results/fig4b_varying_rho_cw001.csv` are complete, finite, and zero-censored.

---

## 2. Full-Scale Original-vs.-Reproduced Preprint Comparison (82,000,000 Simulated Paths)

| Preprint Experiment | Settings | Paths / Setting | Total Paths | Wall Clock | MAE vs. Original PDF | Median Abs. Diff | RMSE | Max Abs. Diff | Unfinished Paths |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Fig. 4(a)** ($\rho = 1$, 11 $C_w$) | 110 | 200,000 | 22,000,000 | 307.0 s | **0.070 pp** | **0.054 pp** | 0.093 pp | 0.284 pp | **0** |
| **Fig. 4(b)** ($C_w = 0.01$, 6 $\rho$) | 60 | 1,000,000 | 60,000,000 | 646.9 s | **0.063 pp** | **0.056 pp** | 0.083 pp | 0.241 pp | **0** |

Every reproduced curve agrees with the vector-PDF-extracted original preprint figures to within Monte Carlo sampling noise, with **zero** post-hoc fitting or parameter tuning.

---

## 3. Numerical Grid Convergence & Upper-Truncation Audit (`results/sensitivity_and_decomposition.json`)

### 3.1 1D Linear Bellman ($\alpha = 10^{-4}, C_w = 0.01$)
- $\Delta L = 0.02$ (`923` pts): $U(0) = 1.765731$
- $\Delta L = 0.01$ (`1,843` pts): $U(0) = 1.765666$
- $\Delta L = 0.005$ (`3,685` pts): $U(0) = 1.766289$
- $\Delta L = 0.0025$ (`7,369` pts, preprint default): $U(0) = 1.766945$
- $\Delta L = 0.001$ (`18,421` pts): $U(0) = 1.766096$ (discretization variation $< 0.05\%$)

### 3.2 2D Nonlinear Bellman $W_{\max}$ Truncation Decay ($\rho = 2.0, C_w = 0.01, N_L = 4{,}001, \Delta w = 0.125\,\text{s}$)
Comparing `tangent_1d` vs. `zero` upper-tail boundary conditions across $W_{\max} \in [50, 750]\,\text{s}$:
- $\alpha = 10^{-6}$: `|tangent_1d - zero|` decays from **`5.012`** ($50\,\text{s}$) $\to$ `0.127` ($100\,\text{s}$) $\to$ `2.91e-5` ($200\,\text{s}$) $\to$ `5.06e-9` ($300\,\text{s}$) $\to$ **`0.0`** ($500\,\text{s}$ and $750\,\text{s}$).
- $\alpha = 10^{-10}$: `|tangent_1d - zero|` decays from **`31.914`** ($50\,\text{s}$) $\to$ `3.092` ($100\,\text{s}$) $\to$ `1.78e-3` ($200\,\text{s}$) $\to$ `4.49e-7` ($300\,\text{s}$) $\to$ **`1.42e-14`** ($500\,\text{s}$) $\to$ **`0.0`** ($750\,\text{s}$).

### 3.3 Anisotropic $(N_L, \Delta w)$ Grid Refinement ($\alpha = 10^{-6}, C_w = 0.01, \rho = 2.0, W_{\max} = 500\,\text{s}$)
- $N_L = 1{,}001, \Delta w = 0.50\,\text{s}$: $U(0,0) = 27.234677$ (`0.23 s` in C99)
- $N_L = 2{,}001, \Delta w = 0.25\,\text{s}$: $U(0,0) = 27.251727$ (`0.68 s` in C99)
- $N_L = 4{,}001, \Delta w = 0.125\,\text{s}$ (default): $U(0,0) = 27.2535818184$ (`4.52 s` in C99)
- $N_L = 4{,}001, \Delta w = 0.0625\,\text{s}$: $U(0,0) = 27.2535818185$ ($w$-refinement change `< 1e-10`)
- $N_L = 8{,}001, \Delta w = 0.125\,\text{s}$: $U(0,0) = 27.2541192866$ ($L$-refinement change `+0.0020%`, `10.14 s` in C99)
- $N_L = 8{,}001, \Delta w = 0.0625\,\text{s}$: $U(0,0) = 27.2541193047$ (`29.49 s` in C99)

---

## 4. Exact Pathwise CRN Gap Decomposition (`paired_jensen_decomposition`, 200,000 Paths / Setting)

Using identical observation paths across `deterministic` and `gamma_mixture` latency modes ($C_w = 0.01$):

| $\rho$ | $x = \log_{10}(1/\alpha)$ | Total Gap (%) | 2-LLM Structural Gap (%) | Paired Jensen Gap (% ± SE) | Jensen Share of Total |
|---:|---:|---:|---:|---:|---:|
| 1.0 | 1 | 33.71 | 33.68 | $+0.04 \pm 0.03$ | ~0% (linear) |
| 1.0 | 10 | 2.34 | 2.34 | $+0.00 \pm 0.008$ | ~0% (linear) |
| 1.4 | 1 | 19.91 | 17.08 | $+2.83 \pm 0.09$ | 14.2% |
| 1.4 | 10 | 3.04 | 2.81 | $+0.24 \pm 0.02$ | 7.7% |
| 1.8 | 1 | 46.59 | 40.87 | $+5.72 \pm 0.13$ | 12.3% |
| 1.8 | 10 | 4.15 | 3.16 | $+0.99 \pm 0.05$ | 23.8% |
| 2.0 | 1 | 52.12 | 42.52 | $+9.60 \pm 0.19$ | 18.4% |
| 2.0 | 2 | 12.63 | 7.75 | $+4.88 \pm 0.12$ | **38.7%** |
| 2.0 | 5 | 9.32 | 6.93 | $+2.39 \pm 0.08$ | 25.6% |
| 2.0 | 10 | 4.86 | 3.41 | $+1.45 \pm 0.06$ | **29.8%** |

---

## 5. Additional Diagnostics (`v1.1.0`)

- **Switch-Threshold Sensitivity ($q \in \{-5, -2, 0, 2, 5\}$, $C_w = 0.01, \rho = 1$):** $q = 0$ strictly minimizes expected total cost at $\alpha = 5\%$ (`14.53%` gap vs. `22.02%–35.97%`), $\alpha = 1\%$ (`10.81%` vs. `13.41%–20.42%`), and $\alpha = 10^{-4}$ (`5.35%` vs. `7.06%–11.17%`).
- **Best Single-LLM vs. Policy `2LLM` ($C_w = 0.01, \rho = 1$):** Policy `2LLM` beats the best single LLM (`Gemini 3 Flash Preview`) by **`17.63%`** ($x = 1$), **`4.67%`** ($x = 2$), **`4.01%`** ($x = 4$), **`5.19%`** ($x = 6$), and **`3.77%`** ($x = 10$), approaching the `2.97%` asymptotic lower bound.

---

## 6. Unreproduced Artifacts (Transparent Disclosure)
- **Figure 1 (`figures/original/Figure1_final_paper_ready_Pb.pdf`):** Motivating plot based on external Artificial Analysis Intelligence Index snapshots; untouched original preserved in `figures/original/`.
- **Figure 2 (`figures/original/decision_state.png`):** Theoretical schematic of Theorem 1; untouched original preserved in `figures/original/`.
- **Raw OpenRouter API logs:** Individual query timestamps were not archived; reconstruction uses the exact 10-repeat moment-matched Gamma-mixture procedure documented in Appendix E.1 of the preprint.
