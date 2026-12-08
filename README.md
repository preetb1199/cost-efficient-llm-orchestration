# Cost-Efficient LLM Orchestration

[![Numerical Verification CI](https://github.com/preetb1199/cost-efficient-llm-orchestration/actions/workflows/ci.yml/badge.svg)](https://github.com/preetb1199/cost-efficient-llm-orchestration/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/preetb1199/cost-efficient-llm-orchestration?label=release)](https://github.com/preetb1199/cost-efficient-llm-orchestration/releases/tag/v1.1.0)
[![Tests](https://img.shields.io/badge/tests-20%20passing-brightgreen)](tests/)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](pyproject.toml)
[![arXiv Preprint](https://img.shields.io/badge/arXiv-2604.01086v3-b31b1b.svg)](https://arxiv.org/abs/2604.01086)
[![Project Webpage](https://img.shields.io/badge/project%20webpage-live-3B6EA5.svg)](https://www.preet-baxi.com/cost-efficient-llm-orchestration/)

<p align="center">
  <a href="https://www.preet-baxi.com/cost-efficient-llm-orchestration/">Project Webpage</a> &middot;
  <a href="docs/COST_ORCHESTRATION_RESEARCH_OVERVIEW.pdf">1-Page Research Overview (PDF)</a> &middot;
  <a href="docs/methodology.md">Mathematical Foundations</a> &middot;
  <a href="docs/reproduction_report.md">Reproduction Report</a> &middot;
  <a href="#installation--quickstart">Quick Start</a>
</p>

![Cost-Efficient LLM Orchestration Architecture](docs/figures/fig01_architecture_pipeline.png)
*([SVG](docs/figures/svg/fig01_architecture_pipeline.svg) · [PDF](docs/figures/pdf/fig01_architecture_pipeline.pdf)) · See also [CRN Jensen Gap & 2LLM Savings](docs/figures/fig05_crn_jensen_and_2llm_savings.png) and [2D Bellman Truncation & q-Sweep](docs/figures/fig06_bellman_truncation_and_q_sweep.png).*

A reproducible Python/C99 numerical framework for **cost- and latency-efficient adaptive Large Language Model (LLM) orchestration** in binary classification using Bayesian sequential inference, moment-matched Gamma-mixture Monte Carlo simulation, Common Random Numbers (CRN) variance decomposition, and 1D/2D Bellman dynamic-programming benchmarks.

> **Provenance, Preprint Status & Clean-Room Reconstruction Disclosure**
>
> This repository provides an **independently engineered, AI-assisted clean-room reconstruction** of the numerical methodology and figure-generation pipeline for the **preprint** (under review at *Management Science*; not yet a peer-reviewed journal publication):
>
> > G. Li, J. Liang, M. Liu, Y. Lei, S. Jasin, F. Yang, and P. Baxi (2026),  
> > *"Sequential Sampling for Binary Classification: Two LLMs are (Almost) All You Need"*,  
> > `arXiv:2604.01086v3` (Preprint, under review at *Management Science*).
>
> Because the original August–September 2026 2D Bellman and Gamma-mixture production scripts and raw OpenRouter API transcripts were not retained in archival storage, this software was reconstructed strictly from the preserved mathematical specification (`arXiv:2604.01086v3`) and the recovered 18-LLM, 10-repeat $\mu$-MATH summary workbook ([`data/recovered/mu_math_18_model_10_repeat_summary_latency.xlsx`](data/recovered/mu_math_18_model_10_repeat_summary_latency.xlsx)). It is explicitly distinguished from the historical codebase and reproduces all **170 preprint settings across 82,000,000 simulated trajectories** to `0.063–0.070 pp` MAE at `$0.00` API spend.

---

## Computational Architecture

```mermaid
flowchart TD
    A["Recovered Empirical Archive<br/>data/recovered/ (18-LLM mu-MATH Excel,<br/>specialist matrices, Bellman CSVs, vector PDFs)"]
        --> B["Data Preparation & Validation<br/>scripts/prepare_recovered_data.py<br/>model_statistics.py / benchmark.py"]
    B --> C["Schema-Validated Dataset<br/>data/processed/mu_math_18_llms.json<br/>(+ data/example/synthetic_3_llms.json)"]

    C --> D["Bayesian Core & Specialist Selection<br/>likelihood.py | information_rates.py<br/>specialist_selection.py | sequential_policy.py"]
    C --> E["10-Repeat Gamma-Mixture Latencies<br/>waiting_time.py"]

    D --> F["Engine 1: Vectorized Active-Set Monte Carlo<br/>monte_carlo.py<br/>SeedSequence CRN + Chan-Welford Variance"]
    E --> F

    D --> G["Engine 2: Deterministic-Latency Bellman DP<br/>bellman_linear.py (1D, rho = 1)<br/>bellman_nonlinear.py (2D Augmented, rho >= 1)"]
    G -.-> H["Auto-Compiled C99 Kernel (~100x speedup)<br/>src/llm_orchestration/_fast_kernels.c<br/>(Pure-NumPy fallback verified < 1e-12)"]

    F --> I["Checkpointed Evaluation & Audits<br/>evaluation.py | experiments/run_*.py<br/>results/*.csv & *.json manifests"]
    G --> I

    I --> J["Figure Generation & Verification<br/>scripts/generate_figures.py -> figures/reproduced/<br/>tests/ (20/20 automated unit & audit tests)"]
```

---

## Empirical Model Characterization (18-LLM $\mu$-MATH Benchmark)

The recovered benchmark characterizes **18 OpenRouter-callable LLMs** across `1,084` labeled university-level mathematical verification tasks repeated `10` times (`195,120` total API evaluations, `0` invalid outputs; full table in [`data/processed/mu_math_18_llms_summary.csv`](data/processed/mu_math_18_llms_summary.csv)). Across the 18-model pool, monetary cost spans **15.5×** (`0.0258` to `0.3995` cents/query), mean latency spans **7.5×** (`3.75` to `27.96` s), and KL information rates span **4.7×** (`0.34` to `1.64` nats/query).

![Recovered 18-LLM mu-MATH Model Characteristics](figures/reproduced/fig3_model_characteristics_reproduced.png)
*Reproduced Figure 3 ([`figures/reproduced/fig3_model_characteristics_reproduced.png`](figures/reproduced/fig3_model_characteristics_reproduced.png); vector PDF in [`figures/reproduced/fig3_model_characteristics_reproduced.pdf`](figures/reproduced/fig3_model_characteristics_reproduced.pdf)): empirical TPR (γ_A) vs. TNR (γ_B), marker size proportional to speed (1/μ_j), and color encoding monetary cost c_j.*

### Pareto-Dominant Specialist Highlights

Because asymmetric binary channels produce distinct per-query KL information rates $I_{j,A}$ (when $\theta = A$) and $I_{j,B}$ (when $\theta = B$), Policy `2LLM` automatically selects complementary specialists across $(C_w, \rho, \alpha)$ regimes:

| Model (from 18-LLM Pool) | Accuracy | TPR ($\gamma_{j,A}$) | TNR ($\gamma_{j,B}$) | Cost $c_j$ (cents) | Mean Latency $\mu_j$ (s) | $I_{j,A}$ (nats) | $I_{j,B}$ (nats) | Dominant Specialist Role |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Gemini 3 Flash Preview** | 88.52% | 90.35% | 86.40% | 0.2412 | 5.16 | 1.4994 | 1.6364 | $B$-specialist (all $C_w \ge 0.005$, all $\rho$); also $A$-specialist for $\rho \ge 1.4, x \ge 2$ |
| **Gemini 2.5 Flash** | 79.76% | 72.68% | 87.94% | 0.1435 | 3.81 | 0.9861 | 0.8114 | Fast high-TNR $A$-specialist across $C_w \in [0.01, 1.2]$ ($\rho = 1$) & $\rho \le 1.4, x = 1$ |
| **Mistral Small 3.2 24B** | 75.26% | 72.81% | 78.09% | 0.0258 | 10.25 | 0.5875 | 0.5607 | Ultra-low-cost specialist at $C_w \in \lbrace 0.001, 0.005 \rbrace$ ($\rho = 1$) |

---

## Original-vs.-Reproduced Preprint Validation (82,000,000 Paths)

Independent full-scale execution on [`data/processed/mu_math_18_llms.json`](data/processed/mu_math_18_llms.json) reproduces Figures 4(a) and 4(b) of `arXiv:2604.01086v3` directly from first principles with **zero curve-fitting or post-hoc tuning**, matching vector-PDF-extracted reference curves ([`data/recovered/original_fig4a_fig4b_vector_reference.json`](data/recovered/original_fig4a_fig4b_vector_reference.json)) to within pure Monte Carlo sampling precision:

| Preprint Experiment | Settings | MC Paths / Setting | Total Simulated Paths | Bellman Benchmark Solver | MAE vs. Original PDF | Median Abs. Diff | RMSE | Max Abs. Diff | Unfinished Paths |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| **Figure 4(a)** ($\rho = 1$, 11 $C_w$ values) | 110 | 200,000 | 22,000,000 | 1D Linear ($\Delta L = 0.0025$) | **0.070 pp** | **0.054 pp** | 0.093 pp | 0.284 pp | **0** |
| **Figure 4(b)** ($C_w = 0.01$, 6 $\rho$ values) | 60 | 1,000,000 | 60,000,000 | 2D Augmented ($N_L = 4{,}001$, $\Delta w = 0.125\,\text{s}$, $W_{\max} = 500\,\text{s}$) | **0.063 pp** | **0.056 pp** | 0.083 pp | 0.241 pp | **0** |

Machine-readable comparisons: [`results/original_vs_reproduced_summary.json`](results/original_vs_reproduced_summary.json), [`results/comparison_fig4a_original_vs_reproduced.csv`](results/comparison_fig4a_original_vs_reproduced.csv), and [`results/comparison_fig4b_original_vs_reproduced.csv`](results/comparison_fig4b_original_vs_reproduced.csv). Untouched original preprint figures are archived read-only in [`figures/original/`](figures/original/).

| Figure 4(a): Varying Waiting-Cost Weight $C_w$ ($\rho = 1$) | Figure 4(b): Varying Waiting-Penalty Curvature $\rho$ ($C_w = 0.01$) |
| :---: | :---: |
| ![Reproduced Fig 4a Varying Cw](figures/reproduced/fig4a_gap_varying_cw_reproduced.png) | ![Reproduced Fig 4b Varying Rho](figures/reproduced/fig4b_gap_varying_rho_reproduced.png) |
| *110 settings, 22M paths; MAE `0.070 pp` vs. original vector PDF* | *60 settings, 60M paths; MAE `0.063 pp` vs. original vector PDF* |

---

## Independent Numerical Audits (`v1.1.0`, 20/20 Automated Tests)

All **20/20 automated unit and numerical verification tests** (`python3 -m unittest discover -s tests -v`) pass in `~0.8 s` locally and on GitHub Actions CI ([`ci.yml`](.github/workflows/ci.yml)). Beyond reproducing Figures 3, 4(a), and 4(b), [`experiments/run_sensitivity_checks.py`](experiments/run_sensitivity_checks.py) ([`results/sensitivity_and_decomposition.json`](results/sensitivity_and_decomposition.json)) establishes five independent numerical diagnostics:

| Audit Diagnostic | Key Quantitative Result | Implementation / Artifact |
|---|---|---|
| **Exact Pathwise CRN Jensen Gap Decomposition** | Separates Policy `2LLM`'s structural restriction gap from convex stochastic-latency Jensen variance ($\mathbb{E}[W^\rho] > (\mathbb{E}[W])^\rho$) on identical trajectories: stochastic latency accounts for **`+0.00 ± 0.008 pp`** (~0%) at $\rho = 1$, rising to **`38.7%`** of the gap at $\rho = 2, x = 2$ (`+4.88 ± 0.12 pp`) and **`29.8%`** at $\rho = 2, x = 10$ (`+1.45 ± 0.06 pp`). | `paired_jensen_decomposition` in [`monte_carlo.py`](src/llm_orchestration/monte_carlo.py) |
| **2D Bellman $W_{\max}$ Truncation Decay** | Compares `tangent_1d` vs. `zero` upper-tail boundaries across $W_{\max} \in [50, 750]\,\text{s}$ ($\rho = 2$): boundary discrepancy drops exponentially from `5.01` ($\alpha = 10^{-6}$) and `31.91` ($\alpha = 10^{-10}$) at $W_{\max} = 50\,\text{s}$ down to **`0.0`** and **`1.4e-14`** by $W_{\max} = 500\,\text{s}$. | [`bellman_nonlinear.py`](src/llm_orchestration/bellman_nonlinear.py) & `test_16` |
| **Anisotropic $(N_L, \Delta w)$ Grid Refinement** | Refining up to $8{,}001 \times 8{,}001$ ($\Delta w = 0.0625\,\text{s}$) isolates $w$-interpolation error (`< 1e-10`, because $w^2$ is affine in $w$ along increments) from $L$-discretization error (`+0.0020%`). | `run_sensitivity_checks.py` & `test_17` |
| **Switch-Threshold Sensitivity ($q$-Sweep)** | Sweeping the switching threshold $q \in \lbrace -5, -2, 0, 2, 5 \rbrace$ at $C_w = 0.01, \rho = 1$ confirms $q = 0$ achieves minimum expected total cost across $\alpha \in \lbrace 0.05, 0.01, 10^{-4} \rbrace$. | [`results/sensitivity_and_decomposition.json`](results/sensitivity_and_decomposition.json) |
| **Policy `2LLM` vs. Best Single-LLM Savings** | At $C_w = 0.01, \rho = 1$, Policy `2LLM` reduces expected total cost vs. the best single LLM (`Gemini 3 Flash Preview`) by **`17.63%`** at $x = 1$, **`4.67%`** at $x = 2$, and **`3.77%`** at $x = 10$ (converging toward the `2.97%` asymptotic lower bound), while empirical error rates remain strictly $\le \alpha$. | [`results/sensitivity_and_decomposition.json`](results/sensitivity_and_decomposition.json) |
| **Numerical Hardening & Artifact Integrity** | Chan–Welford parallel batch variance merging (`test_18`), exact asymmetric-prior zero-query stopping (`test_14`), overflow-free LLR stability down to $\alpha = 10^{-15}$ and $\lvert L \rvert = 500$ (`test_19`), and full 170-setting production CSV integrity verification (`test_20`). | [`tests/test_phase_d_independent_audit.py`](tests/test_phase_d_independent_audit.py) |

See [`docs/reproduction_report.md`](docs/reproduction_report.md) for the complete 20-test inventory and numerical tables.

---

## Installation & Quickstart

### Installation

```bash
git clone https://github.com/preetb1199/cost-efficient-llm-orchestration.git
cd cost-efficient-llm-orchestration

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

### 1. Fast Verification Suite (`~0.8 s`, Recommended First Step)

Runs all **20 automated unit, Bellman, C99-vs.-NumPy, CRN, and artifact-integrity tests** with zero full-scale simulation overhead:

```bash
python3 -m unittest discover -s tests -v
```

### 2. Fast Synthetic 3-LLM Smoke Test (`~0.2 s`, Zero Full-Scale Compute)

Validates end-to-end specialist selection, 2D nonlinear Bellman DP, and Gamma-mixture Monte Carlo on the self-contained synthetic benchmark [`data/example/synthetic_3_llms.json`](data/example/synthetic_3_llms.json) (see also [`configs/example_synthetic.yaml`](configs/example_synthetic.yaml)):

```bash
python3 -c "
from llm_orchestration.benchmark import load_dataset_json
from llm_orchestration.evaluation import evaluate_point

ds = load_dataset_json('data/example/synthetic_3_llms.json')
pt = evaluate_point(
    ds, x_alpha=2, c_w=0.01, rho=1.5, n_paths=10000, seed=42,
    solver_mode='nonlinear_2d', nonlinear_num_l=501, nonlinear_delta_w=0.5, nonlinear_w_max=100.0
)
print(f'Specialists: A={pt.specialist_a}, B={pt.specialist_b} | '
      f'MC={pt.mc_total_cost:.4f}±{pt.mc_se_total_cost:.4f} | '
      f'Bellman={pt.bellman_cost:.4f} | Gap={pt.relative_gap_pct:.2f}% | '
      f'Unfinished={pt.mc_unfinished_paths}')
"
```

Expected output (`~0.18 s` on Apple Silicon):
```text
Specialists: A=Synthetic-Specialist-A, B=Synthetic-Specialist-B | MC=1.4975±0.0115 | Bellman=1.3496 | Gap=10.96% | Unfinished=0
```

### 3. Full-Scale Preprint Reproduction (82,000,000 Paths, Resumable, `$0.00` API Spend)

All full-scale CSV outputs and figures are already committed in [`results/`](results/) and [`figures/reproduced/`](figures/reproduced/). To regenerate everything from scratch from the recovered Excel workbook (runners checkpoint after each setting and resume cleanly by default; pass `--no-resume` to recompute from scratch):

```bash
# 1. Regenerate schema-validated JSON/CSV inputs from data/recovered/
python3 scripts/prepare_recovered_data.py

# 2. Full-scale Figure 4(a) sweep (110 settings x 200,000 paths = 22M paths, ~5.1 min)
python3 experiments/run_fig4a_varying_cw.py --no-resume

# 3. Full-scale Figure 4(b) sweep (60 settings x 1,000,000 paths = 60M paths, ~10.8 min with C99)
python3 experiments/run_fig4b_varying_rho.py --no-resume

# 4. Numerical sensitivity, W_max truncation, grid refinement, and CRN decomposition audits (~2.5 min)
python3 experiments/run_sensitivity_checks.py

# 5. Regenerate all reproduced PDF/PNG figures and original-vs.-reproduced comparison tables (~3 s)
python3 scripts/generate_figures.py
```

---

## Expected Runtime, Memory, C99 Acceleration & NumPy Fallback

| Workload | Scale | Typical Wall Clock (Apple Silicon / M-series) | Peak RAM | Backend Notes |
|---|---|---:|---:|---|
| `unittest` verification suite | 20 tests | **~0.8 s** | `< 100 MB` | Tests both C99 & pure-NumPy paths |
| Synthetic 3-LLM smoke test | 10,000 paths + $501 \times 201$ 2D grid | **~0.2 s** | `< 100 MB` | Instant end-to-end check |
| `run_fig4a_varying_cw.py` | 110 settings, 22M MC paths, 1D Bellman | **~5.1 min** (`307.0 s`) | `< 150 MB` | Pure NumPy vectorized active-set MC (`B = 100k` batch) |
| `run_fig4b_varying_rho.py` | 60 settings, 60M MC paths, $4{,}001 \times 4{,}001$ 2D Bellman | **~10.8 min** (`646.9 s`) | `~200 MB` | C99 `_fast_kernels.c` (`~4.5–5.7 s` / 2D grid; 128 MB float64 grid) |
| `run_sensitivity_checks.py` | Truncation sweep + $8{,}001 \times 8{,}001$ grid + CRN | **~2.5 min** | `~550 MB` | $8{,}001 \times 8{,}001$ float64 grid (`512 MB`, `~29.5 s` in C99) |
| `scripts/generate_figures.py` | Figures 3, 4(a), 4(b) + CSV comparisons | **~3 s** | `< 150 MB` | Reads `results/` + `data/processed/` |

**C99 Acceleration & Pure-NumPy Fallback:**
- By default (`backend="auto"` in [`bellman_nonlinear.py`](src/llm_orchestration/bellman_nonlinear.py)), if `clang` or `gcc` is available on `PATH`, the solver compiles [`src/llm_orchestration/_fast_kernels.c`](src/llm_orchestration/_fast_kernels.c) once with `-O3 -shared -fPIC` into a cached shared library under the system temp directory (`llm_orchestration_kernels/`), accelerating 2D single-pass backward induction by **~100×** (`~4.5–5.7 s` per $4{,}001 \times 4{,}001$ grid vs. several minutes in pure Python/NumPy).
- On machines without a C compiler—or when explicitly passing `backend="numpy"` to `solve_nonlinear_bellman(...)`—the solver transparently executes the pure-NumPy reference implementation, verified in `tests/test_bellman_and_mc.py` to match the C99 kernel to **`< 1e-12`** across both $\rho = 1$ and $\rho > 1$.

---

## Repository Layout & Documentation Index

```text
cost-efficient-llm-orchestration/
├── .github/workflows/ci.yml   # Automated 20-test GitHub Actions CI
├── CHANGELOG.md               # Release history (v1.0.0, v1.1.0, documentation polish)
├── CITATION.cff               # Machine-readable software & preprint citation metadata
├── LICENSE                    # MIT License (scoped strictly to reconstructed software)
├── NOTICE                     # Scope boundary separating MIT software from collaborative data/figures
├── configs/                   # YAML experiment configs (Fig 4a, Fig 4b, synthetic example)
├── data/
│   ├── recovered/             # Preserved original spreadsheets, CSVs, & vector-PDF curve JSON
│   ├── processed/             # Schema-validated 18-LLM JSON & CSV inputs
│   └── example/               # Self-contained 3-LLM synthetic dataset for smoke testing
├── docs/
│   ├── methodology.md         # Exact equations, stopping rules, Gamma mixture, & 1D/2D Bellman DP
│   ├── data_provenance.md     # Four-tier provenance separation & missing-artifact disclosure
│   ├── reconstruction_notes.md# Engineering conventions & reconciliation log
│   └── reproduction_report.md # Complete 20-test verification & numerical audit report
├── experiments/               # Checkpointed, resumable CLI experiment & sensitivity runners
├── figures/
│   ├── original/              # Untouched original preprint figures (read-only reference)
│   └── reproduced/            # Independently generated PDF & high-DPI PNG figures
├── results/                   # Machine-readable CSV/JSON outputs, manifests, & comparison tables
├── scripts/                   # Data preparation & figure generation scripts
├── src/llm_orchestration/     # Modular Python package + optional C99 kernel (_fast_kernels.c)
└── tests/                     # 20 automated unit, Bellman, CRN, & artifact-integrity tests
```

---

## Attribution, Transparency & Licensing

- **Collaborative Attribution (Underlying Preprint):** Theoretical formulation, Bayesian sequential asymptotic proofs (Theorems 1–4, Propositions 1–5, Lemmas 1 & A–D), and the manuscript `arXiv:2604.01086v3` (currently a **preprint under review at *Management Science***, not yet peer-reviewed) are collaborative work by **Guokai Li, Jiaxin Liang, Mo Liu, Yanzhe Lei, Stefanus Jasin, Fenghua Yang, and Preet Baxi**. As co-author, Preet Baxi led the Bellman/Monte Carlo numerical study and produced the four empirical preprint figures bearing his initials (`figures/original/Figure1_final_paper_ready_Pb.pdf`, `Figure3_final_paper_ready_PB.pdf`, `Figure4a_final_paper_PB.pdf`, `Figure4b_final_paper_PB.pdf`); the schematic `figures/original/decision_state.png` and theoretical proofs were co-author-led.
- **Software Reconstruction Disclosure:** This Python/C99 package (`src/llm_orchestration/`, `tests/`, `experiments/`, `scripts/`) was independently engineered by Preet Baxi with AI-assisted clean-room software development as a transparent reproducibility companion to the preprint and doctoral dissertation. No credentials, API keys, private host paths, or raw unpublished transcripts are stored in this repository.
- **Software License vs. Collaborative Artifact Rights ([`LICENSE`](LICENSE) & [`NOTICE`](NOTICE)):**
  - **Software (MIT License):** The root [`LICENSE`](LICENSE) file (`MIT`, matching [`pyproject.toml`](pyproject.toml) and [`CITATION.cff`](CITATION.cff)) applies **exclusively** to the independently reconstructed Python/C99 software, tests, experiment runners, synthetic example, and software documentation authored by Preet Baxi.
  - **Collaborative Datasets & Original Preprint Figures (Excluded from MIT):** The recovered collaborative empirical tables in [`data/recovered/`](data/recovered/) (and derived exports in `data/processed/mu_math_18_llms.*`) and untouched original preprint figures in [`figures/original/`](figures/original/) are **not** relicensed under the MIT License; they remain the intellectual property of the seven preprint co-authors (and upstream benchmark creators) and require explicit co-author authorization for third-party redistribution. See [`NOTICE`](NOTICE) and [`docs/data_provenance.md`](docs/data_provenance.md) for full scope boundaries.

### Citation

See [`CITATION.cff`](CITATION.cff) (or click **Cite this repository** on GitHub). BibTeX for the underlying preprint:

```bibtex
@misc{li2026sequential,
  title        = {Sequential Sampling for Binary Classification: Two {LLMs} are (Almost) All You Need},
  author       = {Li, Guokai and Liang, Jiaxin and Liu, Mo and Lei, Yanzhe and Jasin, Stefanus and Yang, Fenghua and Baxi, Preet},
  year         = {2026},
  eprint       = {2604.01086},
  archivePrefix= {arXiv},
  primaryClass = {cs.LG},
  note         = {Preprint (v3), under review at Management Science}
}
```
