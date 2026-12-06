# Changelog

All notable changes to `cost-efficient-llm-orchestration` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/spec/v2.0.0.html). Existing release tags (`v1.0.0` and `v1.1.0`) remain immutable.

---

## [Unreleased] — Documentation & Presentation Polish (`main` after `v1.1.0`)

### Changed
- Redesigned [`README.md`](README.md) to publication-grade scientific software standards:
  - Embedded existing reproduced high-DPI figures (`fig3_model_characteristics_reproduced.png`, `fig4a_gap_varying_cw_reproduced.png`, `fig4b_gap_varying_rho_reproduced.png`).
  - Added working GitHub Actions CI, Release, Tests (`20 passing`), Python (`3.10+`), and `arXiv:2604.01086v3` Preprint badges.
  - Added an accurate Mermaid computational architecture diagram mapping data provenance, core inference, dual Monte Carlo / Bellman DP engines, C99 acceleration, and verification.
  - Showcased Pareto-dominant 18-LLM model characterization highlights, original-vs.-reproduced comparison tables (`0.070 pp` / `0.063 pp` MAE), and `v1.1.0` numerical audit findings.
  - Separated fast verification (`unittest` in `~0.8 s` and synthetic 3-LLM smoke test in `~0.2 s`) from full-scale 82M-path preprint reproduction.
  - Documented expected runtime, peak memory footprint, automatic C99 compilation (`_fast_kernels.c`), and pure-NumPy fallback (`backend="numpy"`).
  - Corrected stale `13 tests` references in `README.md` and [`docs/reproduction_report.md`](docs/reproduction_report.md) to reflect all **20/20** passing automated verification tests.
  - Updated [`CITATION.cff`](CITATION.cff) to `v1.1.0` with `repository-code` URL and explicit preprint status (`arXiv:2604.01086v3`, under review at *Management Science*).
  - Clarified preprint vs. peer-reviewed status, collaborative attribution, AI-assisted clean-room reconstruction disclosure, and public repository licensing notes.

### Added
- Added this [`CHANGELOG.md`](CHANGELOG.md) documenting releases `v1.0.0` and `v1.1.0`.

*Note: Zero numerical algorithms, experimental results, reproduced figures, or frozen historical artifacts were altered in this documentation release.*

---

## [1.1.0] — 2026-12-05 (`559914d`)

### Added
- **Exact pathwise Common Random Numbers (`paired_jensen_decomposition`)** in [`src/llm_orchestration/monte_carlo.py`](src/llm_orchestration/monte_carlo.py) with paired standard errors and 95% confidence intervals, isolating the two-LLM structural restriction gap from convex stochastic-latency Jensen variance (`38.7%` at $\rho = 2, x = 2$; `29.8%` at $\rho = 2, x = 10$; `+0.00 ± 0.008 pp` at $\rho = 1$).
- **Chan–Welford parallel batch variance merging** eliminating catastrophic cancellation across large batched Monte Carlo runs.
- **Expanded verification test suite from 13 to 20 automated tests** ([`tests/test_phase_d_independent_audit.py`](tests/test_phase_d_independent_audit.py)):
  - `test_14_asymmetric_prior_and_immediate_stopping`
  - `test_15_paired_crn_jensen_decomposition`
  - `test_16_bellman_truncation_sensitivity_not_cached`
  - `test_17_anisotropic_grid_refinement_convergence`
  - `test_18_welford_batch_variance_stability`
  - `test_19_floating_point_stability_extreme_regimes`
  - `test_20_production_result_artifacts_integrity`
- **Extended numerical audits** in [`experiments/run_sensitivity_checks.py`](experiments/run_sensitivity_checks.py) and [`results/sensitivity_and_decomposition.json`](results/sensitivity_and_decomposition.json):
  - Independent 2D Bellman $W_{\max}$ truncation decay audit across $W_{\max} \in [50, 750]\,\text{s}$ (`5.01`/`31.91` $\to$ `0.0`/`1.4e-14`).
  - Anisotropic $(N_L, \Delta w)$ grid refinement up to $8{,}001 \times 8{,}001$ ($w$-error `< 1e-10`, $L$-error `+0.0020%`).
  - Switch-threshold $q$-sweep ($q \in \{-5, -2, 0, 2, 5\}$) and Best-Single-LLM vs. Policy `2LLM` cost savings (`17.63%` at $x = 1$ down to `3.77%` at $x = 10$).
- Portable release archive `cost-efficient-llm-orchestration_v1.1.0_portable.zip` attached to GitHub Release `v1.1.0`.

### Fixed
- Hardened exact asymmetric-prior terminal stopping (immediate zero-query stopping when initial prior already meets error tolerance $\alpha$).

---

## [1.0.0] — 2026-12-05 (`7d3fb12`)

### Added
- Initial independently engineered, AI-assisted clean-room Python/C99 reconstruction of the numerical study in Li et al. (2026), *Sequential Sampling for Binary Classification: Two LLMs are (Almost) All You Need* (`arXiv:2604.01086v3`, preprint under review at *Management Science*).
- Core modular package [`src/llm_orchestration/`](src/llm_orchestration/):
  - Schema-validated 18-LLM $\mu$-MATH loader and 10-repeat moment-matched Gamma-mixture latency engine (`model_statistics.py`, `benchmark.py`, `waiting_time.py`).
  - Natural-log LLR, exact KL information rates, hypothesis-specific specialist selection, and Policy `2LLM` (`likelihood.py`, `information_rates.py`, `specialist_selection.py`, `sequential_policy.py`).
  - Vectorized active-set Monte Carlo simulator (`monte_carlo.py`) with `SeedSequence` RNG streams and strict zero-censoring enforcement.
  - 1D linear Bellman DP solver (`bellman_linear.py`) and 2D augmented-state nonlinear Bellman DP solver (`bellman_nonlinear.py`) with auto-compiled C99 acceleration (`_fast_kernels.c`) and pure-NumPy fallback verified to `< 1e-12`.
- Full-scale checkpointed reproduction across all **170 settings** (**82,000,000 simulated paths**, `0` unfinished paths):
  - Figure 4(a): 110 settings, 22M paths, `0.070 pp` MAE vs. original vector PDF.
  - Figure 4(b): 60 settings, 60M paths, `0.063 pp` MAE vs. original vector PDF.
- Initial 13-test verification suite (`tests/test_core.py`, `tests/test_bellman_and_mc.py`), GitHub Actions CI workflow, provenance documentation (`docs/`), and figure generation pipeline (`scripts/generate_figures.py`).

[Unreleased]: https://github.com/preetb1199/cost-efficient-llm-orchestration/compare/v1.1.0...HEAD
[1.1.0]: https://github.com/preetb1199/cost-efficient-llm-orchestration/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/preetb1199/cost-efficient-llm-orchestration/releases/tag/v1.0.0
