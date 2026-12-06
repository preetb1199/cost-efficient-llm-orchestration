#!/usr/bin/env python3
"""Numerical sensitivity, convergence, and exact CRN gap-decomposition diagnostics.

Produces structured JSON diagnostics quantifying:
1. 1D linear Bellman grid discretization sensitivity (delta_L sweep).
2. 2D nonlinear Bellman upper-truncation W_max & tail-boundary convergence
   (W_max in {50, 100, 150, 200, 300, 500, 750} s at alpha in {1e-6, 1e-10})
   plus independent anisotropic (N_L, delta_w) grid refinement up to (8001, 0.0625).
3. Exact pathwise Common-Random-Numbers (CRN) gap decomposition with paired SEs
   and 95% CIs separating (a) two-LLM restriction gap from (b) stochastic-latency
   convex Jensen penalty.
4. Switch-threshold sensitivity q in {-5, -2, 0, 2, 5} at C_w = 0.01, rho = 1.
5. Best single-LLM vs. Two-LLM cost savings and empirical error-rate compliance.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_orchestration.bellman_linear import solve_linear_bellman
from llm_orchestration.bellman_nonlinear import solve_nonlinear_bellman
from llm_orchestration.benchmark import load_dataset_json
from llm_orchestration.evaluation import relative_gap_percent
from llm_orchestration.monte_carlo import (
    paired_jensen_decomposition,
    simulate_policy_monte_carlo,
)
from llm_orchestration.sequential_policy import TwoLLMPolicy
from llm_orchestration.specialist_selection import (
    select_specialists,
    single_model_lower_bound,
)


def main() -> None:
    dataset = load_dataset_json(ROOT / "data" / "processed" / "mu_math_18_llms.json")
    report = {}

    # 1. Linear Bellman grid sensitivity at alpha=1e-4, C_w=0.01
    lin_sens = []
    for dl in [0.02, 0.01, 0.005, 0.0025, 0.001]:
        res = solve_linear_bellman(dataset, alpha=1e-4, c_w=0.01, delta_l=dl)
        lin_sens.append(
            {
                "delta_l": dl,
                "num_points": res.num_grid_points,
                "iterations": res.iterations,
                "value_at_zero": res.value_at_zero,
            }
        )
    report["linear_bellman_grid_sensitivity_alpha1e-4_cw001"] = lin_sens

    # 2a. Nonlinear Bellman W_max truncation & tail_boundary sweep at alpha=1e-6 and 1e-10
    trunc_sweep = []
    for alpha in [1e-6, 1e-10]:
        for wmax in [50.0, 100.0, 150.0, 200.0, 300.0, 500.0, 750.0]:
            r_tan = solve_nonlinear_bellman(
                dataset, alpha=alpha, c_w=0.01, rho=2.0,
                num_l=4001, delta_w=0.125, w_max=wmax, tail_boundary="tangent_1d",
            )
            r_zer = solve_nonlinear_bellman(
                dataset, alpha=alpha, c_w=0.01, rho=2.0,
                num_l=4001, delta_w=0.125, w_max=wmax, tail_boundary="zero",
            )
            trunc_sweep.append(
                {
                    "alpha": alpha,
                    "w_max": wmax,
                    "tangent_1d": r_tan.value_at_zero,
                    "zero_tail": r_zer.value_at_zero,
                    "abs_diff": abs(r_tan.value_at_zero - r_zer.value_at_zero),
                }
            )
    report["nonlinear_bellman_wmax_truncation_sweep"] = trunc_sweep

    # 2b. Independent anisotropic (N_L, delta_w) grid refinement at alpha=1e-6, C_w=0.01, rho=2.0
    nl_sens = []
    for nl, dw, wmax, tb in [
        (1001, 0.5, 500.0, "tangent_1d"),
        (2001, 0.25, 500.0, "tangent_1d"),
        (4001, 0.125, 500.0, "tangent_1d"),
        (4001, 0.0625, 500.0, "tangent_1d"),
        (8001, 0.125, 500.0, "tangent_1d"),
        (8001, 0.0625, 500.0, "tangent_1d"),
    ]:
        t0 = time.perf_counter()
        res = solve_nonlinear_bellman(
            dataset, alpha=1e-6, c_w=0.01, rho=2.0,
            num_l=nl, delta_w=dw, w_max=wmax, tail_boundary=tb,
        )
        elapsed = time.perf_counter() - t0
        nl_sens.append(
            {
                "num_l": nl,
                "delta_w": dw,
                "w_max": wmax,
                "tail_boundary": tb,
                "value_at_zero": res.value_at_zero,
                "wall_time_s": round(elapsed, 3),
                "backend": res.backend_used,
            }
        )
    report["nonlinear_bellman_grid_sensitivity_alpha1e-6_cw001_rho2"] = nl_sens

    # 3. Exact pathwise CRN gap decomposition with paired standard errors and 95% CIs
    decomp = []
    for rho in [1.0, 1.4, 1.8, 2.0]:
        for x_alpha in [1, 2, 5, 10]:
            alpha = 10.0 ** (-x_alpha)
            sel = select_specialists(dataset, alpha=alpha, c_w=0.01, rho=rho)
            pol = TwoLLMPolicy(sel.index_a, sel.index_b, sel.name_a, sel.name_b)
            bell = solve_nonlinear_bellman(
                dataset, alpha=alpha, c_w=0.01, rho=rho,
                num_l=4001, delta_w=0.125, w_max=500.0,
            ).value_at_zero
            seed = 7700 + int(round(rho * 10)) * 100 + x_alpha
            crn = paired_jensen_decomposition(
                dataset, pol, alpha=alpha, c_w=0.01, rho=rho,
                n_paths=200_000, seed=seed,
            )
            gap_total = relative_gap_percent(crn.mean_total_gamma, bell)
            gap_total_se = 100.0 * crn.se_total_gamma / bell
            gap_two_llm = relative_gap_percent(crn.mean_total_det, bell)
            gap_two_llm_se = 100.0 * crn.se_total_det / bell
            gap_jensen = 100.0 * crn.mean_jensen_diff / bell
            gap_jensen_se = 100.0 * crn.se_jensen_diff / bell
            jensen_share = (100.0 * gap_jensen / gap_total) if gap_total > 0 else 0.0
            decomp.append(
                {
                    "rho": rho,
                    "x_alpha": x_alpha,
                    "specialist_a": sel.name_a,
                    "specialist_b": sel.name_b,
                    "bellman_det": bell,
                    "mc_det_2llm": crn.mean_total_det,
                    "mc_det_2llm_se": crn.se_total_det,
                    "mc_gamma_2llm": crn.mean_total_gamma,
                    "mc_gamma_2llm_se": crn.se_total_gamma,
                    "paired_jensen_diff": crn.mean_jensen_diff,
                    "paired_jensen_diff_se": crn.se_jensen_diff,
                    "gap_total_pct": gap_total,
                    "gap_total_se_pct": gap_total_se,
                    "gap_two_llm_only_pct": gap_two_llm,
                    "gap_two_llm_only_se_pct": gap_two_llm_se,
                    "gap_stochastic_latency_jensen_pct": gap_jensen,
                    "gap_stochastic_latency_jensen_se_pct": gap_jensen_se,
                    "jensen_share_pct": jensen_share,
                    "mean_queries": crn.mean_queries,
                    "empirical_error_rate": crn.empirical_error_rate,
                }
            )
    report["gap_decomposition_two_llm_vs_stochastic_latency_crn"] = decomp

    # 4. Switch-threshold sensitivity q in {-5, -2, 0, 2, 5} at C_w=0.01, rho=1, alpha in {0.05, 0.01, 1e-4}
    q_sweep = []
    for alpha in [0.05, 0.01, 1e-4]:
        sel = select_specialists(dataset, alpha=alpha, c_w=0.01, rho=1.0)
        bell = solve_linear_bellman(dataset, alpha=alpha, c_w=0.01, delta_l=0.0025).value_at_zero
        for q_thresh in [-5.0, -2.0, 0.0, 2.0, 5.0]:
            pol_q = TwoLLMPolicy(sel.index_a, sel.index_b, sel.name_a, sel.name_b, switch_threshold=q_thresh)
            mc_q = simulate_policy_monte_carlo(
                dataset, pol_q, alpha=alpha, c_w=0.01, rho=1.0,
                n_paths=200_000, latency_mode="gamma_mixture", seed=9900 + int(q_thresh + 10),
            )
            q_sweep.append(
                {
                    "alpha": alpha,
                    "q_threshold": q_thresh,
                    "bellman_det": bell,
                    "mc_cost": mc_q.mean_total_cost,
                    "mc_se": mc_q.se_total_cost,
                    "gap_pct": relative_gap_percent(mc_q.mean_total_cost, bell),
                    "mean_queries": mc_q.mean_queries,
                    "empirical_error_rate": mc_q.empirical_error_rate,
                }
            )
    report["switch_threshold_sensitivity_cw001_rho1"] = q_sweep

    # 5. Best Single-LLM vs. Policy 2LLM comparison in the active two-specialist regime (C_w=0.01, rho=1)
    single_vs_two = []
    for x_alpha in [1, 2, 4, 6, 10]:
        alpha = 10.0 ** (-x_alpha)
        sel = select_specialists(dataset, alpha=alpha, c_w=0.01, rho=1.0)
        s_idx, s_name, s_lb = single_model_lower_bound(dataset, alpha=alpha, c_w=0.01, rho=1.0)
        bell = solve_linear_bellman(dataset, alpha=alpha, c_w=0.01, delta_l=0.0025).value_at_zero
        pol2 = TwoLLMPolicy(sel.index_a, sel.index_b, sel.name_a, sel.name_b)
        pol1 = TwoLLMPolicy.single_model(dataset, s_idx)
        mc2 = simulate_policy_monte_carlo(dataset, pol2, alpha=alpha, c_w=0.01, rho=1.0, n_paths=200_000, seed=5500 + x_alpha)
        mc1 = simulate_policy_monte_carlo(dataset, pol1, alpha=alpha, c_w=0.01, rho=1.0, n_paths=200_000, seed=5500 + x_alpha)
        saving_pct = 100.0 * (mc1.mean_total_cost - mc2.mean_total_cost) / mc1.mean_total_cost
        single_vs_two.append(
            {
                "x_alpha": x_alpha,
                "alpha": alpha,
                "best_single_model": s_name,
                "specialist_a": sel.name_a,
                "specialist_b": sel.name_b,
                "bellman_det": bell,
                "mc_single": mc1.mean_total_cost,
                "mc_single_se": mc1.se_total_cost,
                "mc_2llm": mc2.mean_total_cost,
                "mc_2llm_se": mc2.se_total_cost,
                "saving_2llm_over_single_pct": saving_pct,
                "asymptotic_saving_lb_pct": 100.0 * (s_lb - sel.lower_bound_total) / s_lb,
                "empirical_error_2llm": mc2.empirical_error_rate,
            }
        )
    report["single_vs_two_llm_cw001_rho1"] = single_vs_two

    out_path = ROOT / "results" / "sensitivity_and_decomposition.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved upgraded sensitivity, CRN decomposition, q-sweep & 1LLM-vs-2LLM diagnostics -> {out_path}")


if __name__ == "__main__":
    main()
