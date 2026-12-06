"""Phase D independent verification and stress tests for cost-efficient-llm-orchestration.

Tests mathematical edge cases, numerical stability, independent Bellman grid &
truncation convergence, true pathwise CRN paired Jensen decomposition, Chan-Welford
batch-variance stability, and integrity of cached production artifacts.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_orchestration.bellman_nonlinear import solve_nonlinear_bellman
from llm_orchestration.benchmark import load_dataset_json
from llm_orchestration.likelihood import (
    llr_increments,
    posterior_prob_a,
    predictive_prob_a,
    stopping_threshold,
)
from llm_orchestration.model_statistics import build_example_two_specialist_dataset
from llm_orchestration.monte_carlo import (
    _WelfordBatchAccumulator,
    paired_jensen_decomposition,
    simulate_policy_monte_carlo,
)
from llm_orchestration.sequential_policy import TwoLLMPolicy
from llm_orchestration.specialist_selection import select_specialists


class TestPhaseDIndependentAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ds = load_dataset_json(ROOT / "data" / "processed" / "mu_math_18_llms.json")
        cls.syn = build_example_two_specialist_dataset()

    def test_14_asymmetric_prior_and_immediate_stopping(self) -> None:
        """Extreme prior (prior_a >= 1 - alpha) stops at 0 queries with exact error rate 1 - prior_a."""
        pol = TwoLLMPolicy.single_model(self.syn, 0)
        res = simulate_policy_monte_carlo(
            self.syn, pol, alpha=0.10, c_w=0.01, rho=1.0,
            n_paths=20_000, prior_a=0.95, latency_mode="deterministic", seed=1234,
        )
        self.assertEqual(res.mean_queries, 0.0)
        self.assertEqual(res.mean_total_cost, 0.0)
        self.assertAlmostEqual(res.empirical_error_rate, 0.05, delta=0.008)

        # Moderate asymmetric prior (prior_a = 0.75, alpha = 0.01) must obey empirical error <= alpha
        res2 = simulate_policy_monte_carlo(
            self.syn, pol, alpha=0.01, c_w=0.01, rho=1.0,
            n_paths=40_000, prior_a=0.75, latency_mode="deterministic", seed=1235,
        )
        self.assertGreater(res2.mean_queries, 0.0)
        self.assertLessEqual(res2.empirical_error_rate, 0.012)

    def test_15_paired_crn_jensen_decomposition(self) -> None:
        """True pathwise CRN yields zero-consistent Jensen diff at rho=1 and strictly positive at rho=2."""
        sel1 = select_specialists(self.ds, alpha=1e-2, c_w=0.01, rho=1.0)
        pol1 = TwoLLMPolicy(sel1.index_a, sel1.index_b, sel1.name_a, sel1.name_b)
        crn1 = paired_jensen_decomposition(
            self.ds, pol1, alpha=1e-2, c_w=0.01, rho=1.0, n_paths=50_000, seed=4242,
        )
        # At rho=1, E[W_gamma - W_det] = 0 -> |mean| should be within 4 * paired SE
        self.assertLess(abs(crn1.mean_jensen_diff), 4.0 * crn1.se_jensen_diff)

        sel2 = select_specialists(self.ds, alpha=1e-2, c_w=0.01, rho=2.0)
        pol2 = TwoLLMPolicy(sel2.index_a, sel2.index_b, sel2.name_a, sel2.name_b)
        crn2 = paired_jensen_decomposition(
            self.ds, pol2, alpha=1e-2, c_w=0.01, rho=2.0, n_paths=50_000, seed=4242,
        )
        # At rho=2, Var(W) > 0 guarantees strictly positive paired Jensen penalty (z > 20)
        self.assertGreater(crn2.mean_jensen_diff, 20.0 * crn2.se_jensen_diff)
        # Verify exact identity mean_total_gamma - mean_total_det == mean_jensen_diff
        self.assertAlmostEqual(
            crn2.mean_total_gamma - crn2.mean_total_det, crn2.mean_jensen_diff, places=10
        )

    def test_16_bellman_truncation_sensitivity_not_cached(self) -> None:
        """Verify 2D Bellman genuinely responds to W_max/tail_boundary at small W_max and converges by 500s."""
        r50_tan = solve_nonlinear_bellman(
            self.ds, alpha=1e-6, c_w=0.01, rho=2.0,
            num_l=1001, delta_w=0.5, w_max=50.0, tail_boundary="tangent_1d",
        )
        r50_zer = solve_nonlinear_bellman(
            self.ds, alpha=1e-6, c_w=0.01, rho=2.0,
            num_l=1001, delta_w=0.5, w_max=50.0, tail_boundary="zero",
        )
        # Small W_max=50s MUST show a large boundary discrepancy (> 1.0 cent)
        self.assertGreater(abs(r50_tan.value_at_zero - r50_zer.value_at_zero), 1.0)

        r500_tan = solve_nonlinear_bellman(
            self.ds, alpha=1e-6, c_w=0.01, rho=2.0,
            num_l=1001, delta_w=0.5, w_max=500.0, tail_boundary="tangent_1d",
        )
        r500_zer = solve_nonlinear_bellman(
            self.ds, alpha=1e-6, c_w=0.01, rho=2.0,
            num_l=1001, delta_w=0.5, w_max=500.0, tail_boundary="zero",
        )
        # By W_max=500s, boundary discrepancy must decay below 1e-12
        self.assertLess(abs(r500_tan.value_at_zero - r500_zer.value_at_zero), 1e-12)

    def test_17_anisotropic_grid_refinement_convergence(self) -> None:
        """Refining (N_L, dw) shrinks successive differences monotonically; w-error << L-error for rho=2."""
        r1 = solve_nonlinear_bellman(self.ds, alpha=1e-4, c_w=0.01, rho=2.0, num_l=501, delta_w=1.0, w_max=300.0)
        r2 = solve_nonlinear_bellman(self.ds, alpha=1e-4, c_w=0.01, rho=2.0, num_l=1001, delta_w=0.5, w_max=300.0)
        r3 = solve_nonlinear_bellman(self.ds, alpha=1e-4, c_w=0.01, rho=2.0, num_l=2001, delta_w=0.25, w_max=300.0)
        d12 = abs(r2.value_at_zero - r1.value_at_zero)
        d23 = abs(r3.value_at_zero - r2.value_at_zero)
        self.assertGreater(d12, 0.0)
        self.assertLess(d23, d12)

        # Halving dw alone at fixed N_L=1001 should be tiny compared to L-refinement error
        r2_fine_w = solve_nonlinear_bellman(self.ds, alpha=1e-4, c_w=0.01, rho=2.0, num_l=1001, delta_w=0.25, w_max=300.0)
        self.assertLess(abs(r2_fine_w.value_at_zero - r2.value_at_zero), 1e-4)
        self.assertLess(abs(r2_fine_w.value_at_zero - r2.value_at_zero), 0.05 * d12)

    def test_18_welford_batch_variance_stability(self) -> None:
        """Chan-Welford parallel batch merge matches exact numpy ddof=1 even with large constant offset."""
        rng = np.random.default_rng(777)
        x = 1e8 + rng.normal(0.0, 0.5, size=10_000)
        acc = _WelfordBatchAccumulator()
        for start in range(0, len(x), 333):
            acc.update_batch(x[start : start + 333])
        self.assertAlmostEqual(acc.mean, float(np.mean(x)), places=6)
        self.assertAlmostEqual(acc.variance, float(np.var(x, ddof=1)), places=6)

    def test_19_floating_point_stability_extreme_regimes(self) -> None:
        """No NaN/Inf/overflow in likelihood functions down to alpha=1e-15 and |L|=500."""
        h = stopping_threshold(1e-15)
        self.assertTrue(math.isfinite(h))
        self.assertAlmostEqual(h, 15.0 * math.log(10.0), delta=1e-12)
        llrs = np.array([-500.0, -50.0, 0.0, 50.0, 500.0])
        p = posterior_prob_a(llrs, prior_a=0.5)
        self.assertTrue(np.all(np.isfinite(p)))
        self.assertLess(p[0], 1e-200)
        self.assertEqual(p[2], 0.5)
        self.assertEqual(p[4], 1.0)
        q = predictive_prob_a(llrs, 0.85, 0.80, prior_a=0.5)
        self.assertTrue(np.all((q > 0.0) & (q < 1.0)))

    def test_20_production_result_artifacts_integrity(self) -> None:
        """Verify cached 82M-path production CSV artifacts are complete, finite, and zero-censored."""
        f4a = ROOT / "results" / "fig4a_varying_cw_rho1.csv"
        f4b = ROOT / "results" / "fig4b_varying_rho_cw001.csv"
        self.assertTrue(f4a.exists(), "Missing results/fig4a_varying_cw_rho1.csv")
        self.assertTrue(f4b.exists(), "Missing results/fig4b_varying_rho_cw001.csv")

        for path, expected_rows in ((f4a, 110), (f4b, 60)):
            with path.open("r", encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(len(rows), expected_rows)
            for row in rows:
                self.assertEqual(int(row["mc_unfinished_paths"]), 0)
                gap = float(row["relative_gap_pct"])
                se = float(row["relative_gap_se_pct"])
                self.assertTrue(math.isfinite(gap) and math.isfinite(se))
                self.assertGreaterEqual(gap, 0.0)
                self.assertGreater(se, 0.0)


if __name__ == "__main__":
    unittest.main()
