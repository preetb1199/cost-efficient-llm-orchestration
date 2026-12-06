# Mathematical and Numerical Methodology

This document summarizes the exact equations implemented in `src/llm_orchestration/` corresponding to Sections 2–7 and Appendix E of Li et al. (2026), *"Sequential Sampling for Binary Classification: Two LLMs are (Almost) All You Need"* (`arXiv:2604.01086v3`).

## 1. Bayesian Sequential Model
- **Latent hypothesis:** $\theta \in \{A, B\}$ with prior $\xi_A = \mathbb{P}(\theta = A) = 1/2$ ($\delta = \ln(\xi_A/\xi_B) = 0$).
- **Model parameters ($j \in \{1, \dots, 18\}$):** True-positive rate $\gamma_{j,A} \in (0.5, 1)$, true-negative rate $\gamma_{j,B} \in (0.5, 1)$, monetary cost $c_j$ (cents/query), deterministic mean latency $\mu_j$ (s), and 10 per-repeat latency means/variances $(\mu_{j,r}, v_{j,r})_{r=1}^{10}$.
- **Natural-log LLR increments (`likelihood.py`):**
  $$\ell_j(A) = \ln\frac{\gamma_{j,A}}{1 - \gamma_{j,B}} > 0, \qquad \ell_j(B) = \ln\frac{1 - \gamma_{j,A}}{\gamma_{j,B}} < 0.$$
- **Posterior stopping rule (Lemma 1):** Stop at $\tau = \inf\{t \ge 0 : |L_t| \ge H_\alpha\}$, where $H_\alpha = \ln((1-\alpha)/\alpha)$ is computed stably via `log1p(-alpha) - log(alpha)`.
- **KL information rates (`information_rates.py`):**
  $$I_{j,A} = \gamma_{j,A}\ell_j(A) + (1 - \gamma_{j,A})\ell_j(B), \qquad I_{j,B} = -\big[\gamma_{j,B}\ell_j(B) + (1 - \gamma_{j,B})\ell_j(A)\big].$$

## 2. Specialist Selection & Policy `2LLM`
With $C_0 = 0$ and symmetric priors ($\delta = 0$), specialists are chosen by:
$$j_\theta^\star(\alpha, C_w, \rho) \in \arg\min_{j \in [18]} \left\{ \frac{H_\alpha c_j}{I_{j,\theta}} + C_w \left(\frac{H_\alpha \mu_j}{I_{j,\theta}}\right)^\rho \right\}, \qquad \theta \in \{A, B\}.$$
Online, Policy `2LLM` queries $j_A^\star$ whenever $L_{t-1} \ge 0$ and $j_B^\star$ whenever $L_{t-1} < 0$.

## 3. Waiting-Time Reconstruction (`waiting_time.py`)
Raw query-level waiting times were not archived; each model's waiting-time distribution is reconstructed as an equally weighted 10-component Gamma mixture matched to each repeat's empirical mean $\mu_{j,r}$ and variance $v_{j,r}$:
$$k_{j,r} = \frac{\mu_{j,r}^2}{v_{j,r}}, \qquad \theta_{j,r} = \frac{v_{j,r}}{\mu_{j,r}}.$$
Zero-variance repeats are represented explicitly as deterministic point masses at $\mu_{j,r}$. Because Gamma distributions are sub-exponential rather than sub-Gaussian, Monte Carlo evaluation tests empirical robustness beyond Assumption 2.

## 4. Pathwise Monte Carlo (`monte_carlo.py`)
Simulates $N_{\mathrm{MC}}$ independent paths (`200,000` for $\rho=1$; `1,000,000` for varying $\rho$) using batched active-set vectorization with separate `SeedSequence`-spawned RNG streams for observations and latencies (enabling exact Common Random Numbers between deterministic and stochastic latency modes). The convex penalty $g(W) = C_w W^\rho$ is applied once to total realized path waiting time $W = \sum_{t=1}^{\tau} T_{j_t, t}$. Unfinished paths are tracked explicitly and never silently censored.

## 5. Deterministic-Latency Bellman Benchmarks
- **Solver A (`bellman_linear.py`, $\rho = 1$):** 1D value iteration on $[-H_\alpha, H_\alpha]$ with spacing $\Delta L = 0.0025$, piecewise-linear interpolation, strict zero boundary outside $(-H_\alpha, H_\alpha)$, and $L_\infty$ tolerance $10^{-9}$.
- **Solver B (`bellman_nonlinear.py`, $\rho \ge 1$):** Transformed zero-terminal 2D augmented-state recursion $U_\alpha(L, w) = V_\alpha(L, w) - C_w w^\rho$ with incremental step costs $c_j + C_w[(w+\mu_j)^\rho - w^\rho]$ over $N_L = 4{,}001$ LLR nodes and $N_w = 4{,}001$ waiting-time slices ($\Delta w = 0.125\text{ s}$, $W_{\max} = 500\text{ s}$). Because $\mu_j \ge 3.75\text{ s} > 0$, backward induction from $w = W_{\max}$ down to $w = 0$ solves the 2D grid in a single exact pass.
