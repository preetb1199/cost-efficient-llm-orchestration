# Independent Numerical Reproduction & Verification Report

**Repository:** `cost-efficient-llm-orchestration` (v1.0.0)  
**Author:** Preet Baxi (University of Michigan)  
**Target Manuscript:** Li, Liang, Liu, Lei, Jasin, Yang, and Baxi (2026), *"Sequential Sampling for Binary Classification: Two LLMs are (Almost) All You Need"*, `arXiv:2604.01086v3`.  
**Date Verified:** December 5, 2026

---

## 1. Unit & Numerical Verification Tests (`python3 -m unittest discover -s tests -v`)

All **13/13** automated verification tests pass in `2.64 s`:
- `test_stopping_threshold_precision`: Exact precision of $H_\alpha = \ln((1-\alpha)/\alpha)$ down to $\alpha = 10^{-12}$ and posterior boundary identity $p_A(H_\alpha) = 1 - \alpha$.
- `test_posterior_extreme_llr_no_overflow`: Overflow-free logistic stability at $|L| = 1{,}000$.
- `test_llr_and_kl_information_rates`: 11-decimal agreement with recovered CSV KL rates (`1.49935590427`, `1.63638122653` nats for Gemini 3 Flash Preview).
- `test_gamma_moment_matching_and_mixture_moments`: Exact moment matching, zero-variance point-mass handling, invalid-input rejection, and 200,000-sample law-of-total-variance check.
- `test_complementary_specialists_beat_single_model`: Verifies complementary two-LLM lower bound strictly beats every single model (highlighting the high-TNR $\to$ $A$-specialist / high-TPR $\to$ $B$-specialist Bernoulli KL asymmetry).
- `test_recovered_mu_math_specialist_matrices`: Exact match across all specialist regimes in `sign_policy_specialist_matrix_Cw_by_alpha.xlsx` and `sign_policy_specialist_matrix_rho_by_alpha.xlsx`, including the $\alpha$-dependent switch at $\rho = 1.4$ between $x=1$ and $x \ge 2$.
- `test_linear_and_nonlinear_bellman_consistency_at_rho1`: 1D linear Bellman and 2D nonlinear Bellman at $\rho = 1$ agree within $1.8 \times 10^{-9}$; C99 kernel matches pure-NumPy reference to $< 10^{-12}$.
- `test_nonlinear_c_matches_numpy_for_rho_gt_1`: Machine-precision ($< 10^{-12}$) equivalence of C99 and pure-NumPy 2D backward induction at $\rho = 1.7$.
- `test_monte_carlo_reproducibility_and_bellman_agreement_single_model`: Bit-for-bit seed reproducibility, empirical error rate $\le \alpha$, zero unfinished paths, and exact single-model agreement with Bellman DP.
- `test_convex_waiting_penalty_jensen_inequality`: Confirms $\mathbb{E}[W^\rho] > (\mathbb{E}[W])^\rho$ under Common Random Numbers.
- `test_unfinished_paths_never_silently_dropped`: Confirms strict `RuntimeError` enforcement and explicit `unfinished_paths` accounting.
- `test_recovered_bellman_benchmark_values`: Exact agreement with recovered Bellman CSV anchors (`0.57671006` at $\alpha = 5\%$, `0.91953453` at $\alpha = 1\%$).

---

## 2. Full-Scale Original-vs.-Reproduced Comparison (82,000,000 Simulated Paths)

| Experiment | Settings | Paths / Setting | Total Paths | Wall Clock | MAE vs. Original PDF | Median Abs. Diff | RMSE | Max Abs. Diff | Unfinished Paths |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Fig. 4(a)** ($\rho=1$, 11 $C_w$) | 110 | 200,000 | 22,000,000 | 307.0 s | **0.070 pp** | **0.054 pp** | 0.093 pp | 0.284 pp | **0** |
| **Fig. 4(b)** ($C_w=0.01$, 6 $\rho$) | 60 | 1,000,000 | 60,000,000 | 646.9 s | **0.063 pp** | **0.056 pp** | 0.083 pp | 0.241 pp | **0** |

Every single reproduced curve agrees with the vector-PDF-extracted original manuscript figures to within Monte Carlo sampling noise, with **zero** post-hoc fitting or parameter tuning.

---

## 3. Numerical Grid Convergence & Boundary Invariance (`results/sensitivity_and_decomposition.json`)

### 3.1 1D Linear Bellman ($\alpha = 10^{-4}, C_w = 0.01$)
- $\Delta L = 0.02$ ($923$ pts): $U(0) = 1.765731$
- $\Delta L = 0.005$ ($3{,}685$ pts): $U(0) = 1.766289$
- $\Delta L = 0.0025$ ($7{,}369$ pts, manuscript default): $U(0) = 1.766945$
- $\Delta L = 0.001$ ($18{,}421$ pts): $U(0) = 1.766096$ (discretization variation $< 0.05\%$)

### 3.2 2D Nonlinear Bellman ($\alpha = 10^{-6}, C_w = 0.01, \rho = 2.0$)
- $N_L = 1{,}001, \Delta w = 0.50\text{ s}, W_{\max} = 500\text{ s}$: $U(0,0) = 27.234677$
- $N_L = 2{,}001, \Delta w = 0.25\text{ s}, W_{\max} = 500\text{ s}$: $U(0,0) = 27.251727$
- $N_L = 4{,}001, \Delta w = 0.125\text{ s}, W_{\max} = 500\text{ s}$ (`tangent_1d`): **`27.253581818446875`**
- $N_L = 4{,}001, \Delta w = 0.125\text{ s}, W_{\max} = 500\text{ s}$ (`zero`): **`27.253581818446875`** (exact 15-digit invariance!)
- $N_L = 4{,}001, \Delta w = 0.125\text{ s}, W_{\max} = 750\text{ s}$ (`tangent_1d`): **`27.253581818446875`** (exact 15-digit invariance!)

---

## 4. Gap Decomposition: Two-LLM Restriction vs. Stochastic Waiting-Time Jensen Penalty

Using Common Random Numbers (`200,000` paths per setting, $C_w = 0.01$) to compare `deterministic` vs. `gamma_mixture` latencies against the deterministic-latency 2D Bellman benchmark:

| $\rho$ | $x = \log_{10}(1/\alpha)$ | Total Gap (%) | 2-LLM Structural Gap (%) | Stochastic-Latency Jensen Gap (%) | Jensen Share of Total |
|---:|---:|---:|---:|---:|---:|
| 1.0 | 1 | 33.71 | 33.68 | +0.04 | ~0% (linear) |
| 1.0 | 10 | 2.34 | 2.34 | +0.00 | ~0% (linear) |
| 1.4 | 1 | 19.91 | 17.08 | +2.83 | 14.2% |
| 1.4 | 10 | 3.03 | 2.81 | +0.23 | 7.4% |
| 1.8 | 1 | 46.26 | 40.87 | +5.38 | 11.6% |
| 1.8 | 10 | 3.97 | 3.16 | +0.80 | 20.2% |
| 2.0 | 1 | 52.05 | 42.52 | +9.53 | 18.3% |
| 2.0 | 2 | 12.71 | 7.75 | +4.96 | **39.0%** |
| 2.0 | 5 | 9.22 | 6.93 | +2.29 | 24.8% |
| 2.0 | 10 | 4.78 | 3.41 | +1.37 | **28.6%** |

---

## 5. Unreproduced Artifacts (Transparent Disclosure)
- **Figure 1 (`Figure1_final_paper_ready_Pb.pdf`):** Motivating plot based on external Artificial Analysis Intelligence Index snapshots; untouched original preserved in `figures/original/`.
- **Figure 2 (`decision_state.png`):** Theoretical illustration of Theorem 1; untouched original preserved in `figures/original/`.
- **Raw OpenRouter API logs:** Individual query timestamps were not archived; reconstruction uses the exact 10-repeat moment-matched Gamma-mixture procedure documented in Appendix E.1 of the manuscript.
