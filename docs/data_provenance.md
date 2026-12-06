# Data Provenance Registry

This repository enforces a strict provenance separation across four categories of artifacts:

1. **Untouched Original Manuscript Figures (`figures/original/`):**
   - `Figure1_final_paper_ready_Pb.pdf`
   - `decision_state.png`
   - `Figure3_final_paper_ready_PB.pdf`
   - `Figure4a_final_paper_PB.pdf`
   - `Figure4b_final_paper_PB.pdf`
   Preserved verbatim (byte-identical) from `Cost_efficient_LLM/fig/` and `arXiv:2604.01086v3`.

2. **Recovered Empirical Benchmark Artifacts (`data/recovered/`):**
   - `mu_math_18_model_10_repeat_summary_latency.xlsx`: Recovered original 18-LLM, 10-repeat $\mu$-MATH summary workbook (`1,084` labeled university-level math verification tasks $\times$ `10` repeats = `10,840` queries/model, zero invalid outputs). Preserves overall Accuracy, F1, TPR ($\gamma_{j,A}$), TNR ($\gamma_{j,B}$), Average Latency ($\mu_j$, Col `L`), Average Cost per Question ($c_j$, Col `N`), pooled latency moments, and all 10 individual repeat means and variances (`Repeat 1..10 Latency (s)` and `Repeat 1..10 Latency Variance (s^2)`).
   - `sign_policy_specialist_matrix_Cw_by_alpha.xlsx`, `sign_policy_specialist_matrix_rho_by_alpha.xlsx`, `specialist_models_by_alpha_and_rho.xlsx`: Preserved specialist-selection reference tables used to validate `specialist_selection.py`.
   - `candidate_model_sets_18_15_13_10_8.csv`, `sign_vs_bellman_18_15_13_10_8_focus_alpha.csv`, `bellman_action_shares_18_15_13_10_8_focus_alpha.csv`: Preserved June 2026 Bellman verification CSVs used to confirm exact natural-log KL rates, Column `L` latency convention, and exact `U(0)` values at $\alpha \in \{5\%, 1\%\}$.
   - `original_fig4a_fig4b_vector_reference.json`: **Digitized / vector-PDF-extracted** curve coordinates decoded directly from the uncompressed matplotlib vector paths of `figures/original/Figure4a_final_paper_PB.pdf` and `Figure4b_final_paper_PB.pdf`. Explicitly tagged `provenance: "digitized_from_original_vector_pdf"`.

3. **Independently Reproduced Numerical Outputs (`results/` & `figures/reproduced/`):**
   - Generated entirely from scratch by executing `experiments/run_fig4a_varying_cw.py`, `experiments/run_fig4b_varying_rho.py`, `experiments/run_sensitivity_checks.py`, and `scripts/generate_figures.py` on `data/processed/mu_math_18_llms.json`.

4. **Missing Original Raw Artifacts (Explicitly Disclosed):**
   - Raw per-query OpenRouter JSON responses and per-query raw latency logs (10,840 individual timestamps per model) were not preserved in the archives. As disclosed in Appendix E.1 of the preprint, the original numerical study itself reconstructed waiting times from the 10 repeat-level moments preserved in `mu_math_18_model_10_repeat_summary_latency.xlsx`, so no raw API re-collection is needed to reproduce Figures 3, 4(a), and 4(b).
   - The original Python scripts used to generate Figure 1 (`Figure1_final_paper_ready_Pb.pdf`, using external Artificial Analysis index data) and the schematic Figure 2 (`decision_state.png`) were not preserved; both original figures remain intact in `figures/original/`.

## Licensing & Redistribution Boundary

- The root [`LICENSE`](../LICENSE) (MIT License) applies **exclusively** to the independently engineered clean-room Python/C99 software, tests, scripts, and synthetic example dataset (`data/example/synthetic_3_llms.json`).
- Collaborative datasets in `data/recovered/` (plus derived exports in `data/processed/mu_math_18_llms.*`) and untouched preprint figures in `figures/original/` are **excluded from the MIT License** and remain the intellectual property of the seven co-authors of `arXiv:2604.01086v3` (and upstream creators of $\mu$-MATH / Artificial Analysis). See [`NOTICE`](../NOTICE) for complete rights boundaries.
