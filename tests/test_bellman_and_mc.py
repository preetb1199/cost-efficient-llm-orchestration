"""Numerical verification tests for Bellman solvers and Monte Carlo simulation."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_orchestration.bellman_linear import solve_linear_bellman
from llm_orchestration.bellman_nonlinear import solve_nonlinear_bellman
from llm_orchestration.benchmark import load_mu_math_xlsx
from llm_orchestration.model_statistics import build_example_two_specialist_dataset
from llm_orchestration.monte_carlo import simulate_policy_monte_carlo
from llm_orchestration.sequential_policy import TwoLLMPolicy


class TestBellmanAndMonteCarlo(unittest.TestCase):
    def test_linear_and_nonlinear_bellman_consistency_at_rho1(self) -> None:
        """At rho = 1, 2D nonlinear Bellman must match 1D linear Bellman closely."""
        syn = build_example_two_specialist_dataset()
        lin = solve_linear_bellman(syn, alpha=1e-3, c_w=0.02, num_points=801)
        nl_np = solve_nonlinear_bellman(
            syn, alpha=1e-3, c_w=0.02, rho=1.0,
            num_l=801, delta_w=0.5, w_max=200.0, backend="numpy", tail_boundary="tangent_1d",
        )
        nl_c = solve_nonlinear_bellman(
            syn, alpha=1e-3, c_w=0.02, rho=1.0,
            num_l=801, delta_w=0.5, w_max=200.0, backend="auto", tail_boundary="tangent_1d",
        )
        # C and NumPy backends must agree to machine precision
        self.assertAlmostEqual(nl_np.value_at_zero, nl_c.value_at_zero, places=12)
        self.assertLess(float(np.max(np.abs(nl_np.value_w0_grid - nl_c.value_w0_grid))), 1e-12)
        # 2D rho=1 must match 1D linear Bellman within value-iteration tolerance (~1e-8)
        self.assertAlmostEqual(lin.value_at_zero, nl_c.value_at_zero, places=8)
        # Terminal boundary conditions strictly zero
        self.assertEqual(lin.value_grid[0], 0.0)
        self.assertEqual(lin.value_grid[-1], 0.0)
        self.assertEqual(nl_c.value_w0_grid[0], 0.0)
        self.assertEqual(nl_c.value_w0_grid[-1], 0.0)

    def test_nonlinear_c_matches_numpy_for_rho_gt_1(self) -> None:
        """Verify compiled C kernel matches pure-NumPy reference to machine precision for rho=1.7."""
        syn = build_example_two_specialist_dataset()
        nl_np = solve_nonlinear_bellman(
            syn, alpha=1e-2, c_w=0.01, rho=1.7,
            num_l=401, delta_w=0.5, w_max=150.0, backend="numpy",
        )
        nl_c = solve_nonlinear_bellman(
            syn, alpha=1e-2, c_w=0.01, rho=1.7,
            num_l=401, delta_w=0.5, w_max=150.0, backend="auto",
        )
        self.assertAlmostEqual(nl_np.value_at_zero, nl_c.value_at_zero, places=12)
        self.assertLess(float(np.max(np.abs(nl_np.value_w0_grid - nl_c.value_w0_grid))), 1e-12)

    def test_monte_carlo_reproducibility_and_bellman_agreement_single_model(self) -> None:
        """For a 1-model dataset, MC with deterministic latency must match Bellman within ~3 SE."""
        syn = build_example_two_specialist_dataset().subset([2])  # Generalist only
        pol = TwoLLMPolicy.single_model(syn, 0)
        bell = solve_linear_bellman(syn, alpha=1e-2, c_w=0.01, delta_l=0.0025)
        mc1 = simulate_policy_monte_carlo(
            syn, pol, alpha=1e-2, c_w=0.01, rho=1.0,
            n_paths=100_000, latency_mode="deterministic", seed=999,
        )
        mc2 = simulate_policy_monte_carlo(
            syn, pol, alpha=1e-2, c_w=0.01, rho=1.0,
            n_paths=100_000, latency_mode="deterministic", seed=999,
        )
        # Exact bit-for-bit reproducibility
        self.assertEqual(mc1.mean_total_cost, mc2.mean_total_cost)
        self.assertEqual(mc1.unfinished_paths, 0)
        # Empirical error rate strictly <= alpha (up to MC noise)
        self.assertLessEqual(mc1.empirical_error_rate, 0.01 + 3.5 * np.sqrt(0.01 * 0.99 / 100_000))
        # Agreement with exact 1-model Bellman
        self.assertLess(abs(mc1.mean_total_cost - bell.value_at_zero), 4.0 * mc1.se_total_cost + 1e-3)

    def test_convex_waiting_penalty_jensen_inequality(self) -> None:
        """For rho > 1, stochastic waiting times must have strictly higher E[W^rho] than deterministic mu."""
        syn = build_example_two_specialist_dataset().subset([2])
        pol = TwoLLMPolicy.single_model(syn, 0)
        mc_det = simulate_policy_monte_carlo(
            syn, pol, alpha=1e-2, c_w=0.05, rho=2.0,
            n_paths=50_000, latency_mode="deterministic", seed=101,
        )
        mc_sto = simulate_policy_monte_carlo(
            syn, pol, alpha=1e-2, c_w=0.05, rho=2.0,
            n_paths=50_000, latency_mode="gamma_mixture", seed=101,
        )
        # Same query trajectory statistics, strictly larger waiting penalty due to Jensen's inequality
        self.assertGreater(mc_sto.mean_waiting_penalty, mc_det.mean_waiting_penalty)

    def test_unfinished_paths_never_silently_dropped(self) -> None:
        syn = build_example_two_specialist_dataset()
        pol = TwoLLMPolicy.single_model(syn, 0)
        with self.assertRaises(RuntimeError):
            simulate_policy_monte_carlo(
                syn, pol, alpha=1e-8, c_w=0.01, rho=1.0,
                n_paths=100, max_steps=1, fail_on_unfinished=True, seed=7,
            )
        diag = simulate_policy_monte_carlo(
            syn, pol, alpha=1e-8, c_w=0.01, rho=1.0,
            n_paths=100, max_steps=1, fail_on_unfinished=False, seed=7,
        )
        self.assertGreater(diag.unfinished_paths, 0)

    def test_recovered_bellman_benchmark_values(self) -> None:
        """Verify 1D linear Bellman reproduces recovered CSV anchors at alpha=5% and alpha=1%."""
        xlsx = ROOT / "data" / "recovered" / "mu_math_18_model_10_repeat_summary_latency.xlsx"
        if not xlsx.exists():
            self.skipTest("Recovered workbook not present.")
        ds = load_mu_math_xlsx(xlsx)
        b05 = solve_linear_bellman(ds, alpha=0.05, c_w=0.01, delta_l=0.0025)
        b01 = solve_linear_bellman(ds, alpha=0.01, c_w=0.01, delta_l=0.0025)
        # Verified recovered CSV anchors: 0.57671006 (alpha=5%) and 0.91953453 (alpha=1%)
        self.assertAlmostEqual(b05.value_at_zero, 0.57671006, delta=5e-4)
        self.assertAlmostEqual(b01.value_at_zero, 0.91953453, delta=5e-4)


if __name__ == "__main__":
    unittest.main()
