# Cost-Efficient LLM Orchestration

Reproducible numerical framework for cost-efficient adaptive Large Language Model (LLM) orchestration using Bayesian sequential inference, moment-matched Gamma-mixture Monte Carlo simulation, and 1D/2D Bellman dynamic programming benchmarks.

> **Important Provenance Notice:** This repository is a **clean-room, independently engineered reconstruction** of the numerical methodology and figure-generation pipeline for:
>
> > G. Li, J. Liang, M. Liu, Y. Lei, S. Jasin, F. Yang, and P. Baxi (2026),  
> > *"Sequential Sampling for Binary Classification: Two LLMs are (Almost) All You Need"*,  
> > `arXiv:2604.01086v3` (under review at *Management Science*).
>
> The original historical scripts used to produce the manuscript's figures were lost; this codebase was reconstructed strictly from the preserved mathematical specification (`main_submission.tex` / `arXiv:2604.01086v3`) and the recovered 18-LLM, 10-repeat $\mu$-MATH summary workbook (`data/recovered/mu_math_18_model_10_repeat_summary_latency.xlsx`). It is **not** presented as the historical original source code.

---

## Reproduction Summary (Recovered 18-LLM $\mu$-MATH Dataset)

Independent full-scale execution on the recovered 18-LLM, 10-repeat $\mu$-MATH empirical dataset reproduces the published Figures 4(a) and 4(b) to within Monte Carlo sampling precision across all **170 settings** (**82,000,000 total simulated paths**):

| Experiment | Settings | MC Paths / Setting | Bellman Solver | MAE vs. Original PDF | Median Abs. Diff | Max Abs. Diff |
|---|---:|---:|---|---:|---:|---:|
| **Figure 4(a)** ($\rho = 1$, 11 $C_w$ values) | 110 | 200,000 | 1D Linear ($\Delta L = 0.0025$) | **0.070 pp** | **0.054 pp** | 0.284 pp |
| **Figure 4(b)** ($C_w = 0.01$, 6 $\rho$ values) | 60 | 1,000,000 | 2D Augmented ($N_L = 4{,}001$, $\Delta w = 0.125\text{ s}$, $W_{\max}=500\text{ s}$) | **0.063 pp** | **0.056 pp** | 0.241 pp |

All 13 unit and numerical verification tests pass (`python3 -m unittest discover -s tests -v`), confirming machine-precision equivalence between the optional C backward-induction kernel and the pure-NumPy reference implementation, exact recovery of the preserved Bellman CSV anchors (`alpha = 5%` and `1%`), exact reproduction of all specialist-selection matrices, and zero censored/unfinished paths.

---

## Repository Layout

```text
cost-efficient-llm-orchestration/
├── configs/                # YAML experiment configurations (Fig 4a, Fig 4b, synthetic example)
├── data/
│   ├── recovered/          # Preserved original spreadsheets, CSVs, and vector-PDF reference curves
│   ├── processed/          # Schema-validated JSON & CSV 18-LLM inputs derived from recovered workbook
│   └── example/            # Self-contained 3-LLM synthetic dataset for fast verification
├── docs/                   # Methodology, data provenance, reconstruction notes, reproduction report
├── experiments/            # Checkpointed, resumable CLI experiment runners
├── figures/
│   ├── original/           # Untouched original manuscript figures (read-only reference)
│   └── reproduced/         # Independently generated vector PDF & high-DPI PNG figures
├── results/                # Machine-readable CSV/JSON outputs, manifests, & comparison tables
├── scripts/                # Data preparation and figure generation scripts
├── src/llm_orchestration/  # Modular Python package (+ optional C99 kernel _fast_kernels.c)
└── tests/                  # Unit & numerical verification suite
```

---

## Quickstart & Reproducing on Another Machine

```bash
# 1. Create a virtual environment and install dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

# 2. Prepare processed JSON/CSV inputs from the recovered 18-model workbook
python3 scripts/prepare_recovered_data.py

# 3. Run the complete unit and numerical verification test suite (~3 seconds)
python3 -m unittest discover -s tests -v

# 4. Run a fast synthetic smoke test or full-scale reproduction (resumable via CSV checkpoints)
python3 experiments/run_fig4a_varying_cw.py --n-paths 200000
python3 experiments/run_fig4b_varying_rho.py --n-paths 1000000
python3 experiments/run_sensitivity_checks.py

# 5. Regenerate all reproduced figures and original-vs-reproduced comparison tables
python3 scripts/generate_figures.py
```

*Performance note:* If `clang` or `gcc` is available on `PATH`, `bellman_nonlinear.py` automatically compiles `src/llm_orchestration/_fast_kernels.c` into a temporary shared library for ~100x faster 2D backward induction (~5.7 s per $4{,}001 \times 4{,}001$ grid on Apple Silicon). On machines without a C compiler, it transparently falls back to an identical pure-NumPy implementation (verified to `< 1e-12`).

---

## Independent Verification (`v1.1.0` Audit)

Release `v1.1.0` expands verification from 13 to **20 independent automated tests** (`python3 -m unittest discover -s tests -v`), adding:
- **Exact pathwise Common Random Numbers (`paired_jensen_decomposition`)** with paired standard errors and 95% CIs (proving stochastic-latency Jensen variance accounts for `38.7%` of the gap at $\rho=2, x=2$ and `29.8%` at $\rho=2, x=10$, while remaining statistically zero at $\rho=1$: `+0.00 ± 0.008 pp`).
- **Chan's parallel batch-merging Welford variance accumulator** (eliminating catastrophic cancellation across large batches) and exact asymmetric-prior terminal stopping.
- **Independent 2D Bellman $W_{\max}$ truncation decay audit** (`W_max = 50..750 s` at $\alpha \in \{10^{-6}, 10^{-10}\}$), proving genuine boundary sensitivity at small $W_{\max}$ (`|tangent_1d - zero| = 5.01` at $50\,\mathrm{s}$ for $\alpha=10^{-6}$; `31.91` for $\alpha=10^{-10}$) and exponential decay to `< 1e-14` by $W_{\max} = 500\,\mathrm{s}$.
- **Anisotropic $(N_L, \Delta w)$ grid-refinement audit up to $8{,}001 \times 8{,}001$**, isolating $w$-interpolation error (`< 1e-10`) from $L$-discretization error (`+0.0020%`).
- **Switch-threshold $q$-sweep (`q in {-5, -2, 0, 2, 5}`)** and **Best Single-LLM vs. Policy 2LLM** savings benchmarks (`17.63%` at $x=1$ down to `3.77%` at $x=10$, converging toward the `2.97%` asymptotic LB).
- **Production CSV artifact integrity checks** across all 170 settings (82,000,000 trajectories, 0 unfinished paths).

---

## Provenance, Reconstruction Transparency, and Licensing

- **Transparent Reconstruction History:** This repository is an **independently engineered, AI-assisted clean-room Python/C99 reconstruction** built from the published mathematical formulation of *Sequential Sampling for Binary Classification: Two LLMs are (Almost) All You Need* (`arXiv:2604.01086v3`) and the recovered 18-LLM, 10-repeat $\mu$-MATH summary workbook (`data/recovered/`). While two early June–July 2026 1D scripts were archived separately, the final August–September 2026 2D Bellman and Gamma-mixture production scripts and raw per-query API logs were not retained. This repository is explicitly distinguished from the historical codebase and independently reproduces all 170 published settings with zero API spend.
- **Security & Privacy:** No API keys, credentials, private host paths, or unpublished raw user transcripts are stored in this repository.
- **License Notice (Pending Co-Author Approval):** All rights reserved pending final co-author publication and licensing approval. Keep this repository **Private** until all co-authors explicitly authorize public open-source licensing. See `CITATION.cff` for full bibliographic citation of the underlying paper.
