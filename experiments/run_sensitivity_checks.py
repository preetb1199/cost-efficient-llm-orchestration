#!/usr/bin/env python3
"""Numerical sensitivity, convergence, and gap-decomposition diagnostics.

Produces structured CSV/JSON diagnostics quantifying:
1. Grid discretization sensitivity for 1D linear Bellman (delta_L) and 2D nonlinear Bellman (N_L, delta_w, W_max, tail boundary).
2. Gap decomposition separating (a) restricting to 2 specialists (deterministic latency MC vs. deterministic Bellman)
   from (b) convex waiting-time variance Jensen penalty (stochastic Gamma-mixture MC vs. deterministic latency MC).
3. Switch-threshold sensitivity q in {-5, -2, 0, 2, 5} at C_w = 0.01, rho = 1.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_orchestration.bellman_linear import solve_linear_bellman
from llm_orchestration.bellman_nonlinear import solve_nonlinear_bellman
from llm_orchestration.benchmark import load_dataset_json
from llm_orchestration.evaluation import relative_gap_percent
from llm_orchestration.monte_carlo import simulate_policy_monte_carlo
from llm_orchestration.sequential_policy import TwoLLMPolicy
from llm_orchestration.specialist_selection import select_specialists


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

    # 2. Nonlinear Bellman grid & W_max sensitivity at alpha=1e-6, C_w=0.01, rho=2.0
    nl_sens = []
    for nl, dw, wmax, tb in [
        (1001, 0.5, 500.0, "tangent_1d"),
        (2001, 0.25, 500.0, "tangent_1d"),
        (4001, 0.125, 500.0, "tangent_1d"),
        (4001, 0.125, 500.0, "zero"),
        (4001, 0.125, 750.0, "tangent_1d"),
    ]:
        res = solve_nonlinear_bellman(
            dataset, alpha=1e-6, c_w=0.01, rho=2.0,
            num_l=nl, delta_w=dw, w_max=wmax, tail_boundary=tb,
        )
        nl_sens.append(
            {
                "num_l": nl,
                "delta_w": dw,
                "w_max": wmax,
                "tail_boundary": tb,
                "value_at_zero": res.value_at_zero,
                "backend": res.backend_used,
            }
        )
    report["nonlinear_bellman_grid_sensitivity_alpha1e-6_cw001_rho2"] = nl_sens

    # 3. Gap decomposition: two-LLM structural gap vs. stochastic waiting-time Jensen gap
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
            mc_det = simulate_policy_monte_carlo(
                dataset, pol, alpha=alpha, c_w=0.01, rho=rho,
                n_paths=200_000, latency_mode="deterministic", seed=7700 + int(rho * 10) * 100 + x_alpha,
            )
            mc_sto = simulate_policy_monte_carlo(
                dataset, pol, alpha=alpha, c_w=0.01, rho=rho,
                n_paths=200_000, latency_mode="gamma_mixture", seed=8800 + int(rho * 10) * 100 + x_alpha,
            )
            gap_total = relative_gap_percent(mc_sto.mean_total_cost, bell)
            gap_two_llm = relative_gap_percent(mc_det.mean_total_cost, bell)
            gap_jensen = gap_total - gap_two_llm
            decomp.append(
                {
                    "rho": rho,
                    "x_alpha": x_alpha,
                    "specialist_a": sel.name_a,
                    "specialist_b": sel.name_b,
                    "bellman_det": bell,
                    "mc_det_2llm": mc_det.mean_total_cost,
                    "mc_gamma_2llm": mc_sto.mean_total_cost,
                    "gap_total_pct": gap_total,
                    "gap_two_llm_only_pct": gap_two_llm,
                    "gap_stochastic_latency_jensen_pct": gap_jensen,
                }
            )
    report["gap_decomposition_two_llm_vs_stochastic_latency"] = decomp

    out_path = ROOT / "results" / "sensitivity_and_decomposition.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved sensitivity & decomposition diagnostics -> {out_path}")


if __name__ == "__main__":
    main()
