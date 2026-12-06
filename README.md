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

*Performance note:* If `clang` or `gcc` is available on `PATH`, `bellman_nonlinear.py` automatically compiles `src/llm_orchestration/_fast_kernels.c` into a temporary shared library for ~100x faster 2D backward induction (~0.25 s per $4{,}001 \times 4{,}001$ grid). On machines without a C compiler, it transparently falls back to an identical pure-NumPy implementation.

---

## License & Citation

Distributed under the MIT License for academic reproducibility. See `CITATION.cff` for full bibliographic citation of the underlying paper.
