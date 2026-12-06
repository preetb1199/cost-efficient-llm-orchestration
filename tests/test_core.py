"""Unit tests for likelihood, information rates, specialist selection, and waiting times."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_orchestration.benchmark import load_mu_math_xlsx
from llm_orchestration.information_rates import kl_information_rates
from llm_orchestration.likelihood import (
    llr_increments,
    posterior_prob_a,
    predictive_prob_a,
    stopping_boundaries,
    stopping_threshold,
)
from llm_orchestration.model_statistics import (
    ModelSpec,
    build_example_two_specialist_dataset,
)
from llm_orchestration.specialist_selection import (
    select_specialists,
    single_model_lower_bound,
)
from llm_orchestration.waiting_time import GammaMixtureLatency, gamma_moment_match


class TestCoreMathematics(unittest.TestCase):
    def test_stopping_threshold_precision(self) -> None:
        for x in range(1, 13):
            alpha = 10.0 ** (-x)
            h = stopping_threshold(alpha)
            expected = math.log((1.0 - alpha) / alpha)
            self.assertAlmostEqual(h, expected, places=12)
        a_b, b_b = stopping_boundaries(1e-4, prior_a=0.5)
        self.assertAlmostEqual(a_b, b_b, places=14)
        # Posterior at stopping boundary equals exactly 1 - alpha
        self.assertAlmostEqual(float(posterior_prob_a(a_b, prior_a=0.5)), 1.0 - 1e-4, places=12)
        self.assertAlmostEqual(float(posterior_prob_a(-b_b, prior_a=0.5)), 1e-4, places=12)

    def test_posterior_extreme_llr_no_overflow(self) -> None:
        vals = posterior_prob_a(np.array([-1000.0, 0.0, 1000.0]), prior_a=0.5)
        self.assertTrue(np.all(np.isfinite(vals)))
        self.assertAlmostEqual(vals[0], 0.0, places=12)
        self.assertAlmostEqual(vals[1], 0.5, places=12)
        self.assertAlmostEqual(vals[2], 1.0, places=12)

    def test_llr_and_kl_information_rates(self) -> None:
        # Verify against Gemini 3 Flash Preview exact KL values from recovered CSV
        ga, gb = 0.9035, 0.8640
        ea, eb = llr_increments(ga, gb)
        self.assertGreater(float(ea), 0.0)
        self.assertLess(float(eb), 0.0)
        ia, ib = kl_information_rates(ga, gb)
        self.assertAlmostEqual(float(ia), 1.49935590426734, places=11)
        self.assertAlmostEqual(float(ib), 1.636381226532388, places=11)
        # Predictive probability bounds
        q = float(predictive_prob_a(0.0, ga, gb, prior_a=0.5))
        self.assertAlmostEqual(q, 0.5 * ga + 0.5 * (1.0 - gb), places=14)

    def test_gamma_moment_matching_and_mixture_moments(self) -> None:
        k, th = gamma_moment_match(5.0, 4.0)
        self.assertAlmostEqual(k * th, 5.0, places=12)
        self.assertAlmostEqual(k * th * th, 4.0, places=12)

        # Zero variance handled explicitly as deterministic point mass
        k0, th0 = gamma_moment_match(3.5, 0.0)
        self.assertTrue(math.isinf(k0))
        self.assertEqual(th0, 0.0)

        # Invalid inputs rejected
        with self.assertRaises(ValueError):
            gamma_moment_match(0.0, 1.0)
        with self.assertRaises(ValueError):
            gamma_moment_match(2.0, -0.1)

        # Law of total variance check via Monte Carlo sample
        mix = GammaMixtureLatency.from_repeat_moments([2.0, 4.0, 6.0], [1.0, 2.0, 0.0])
        self.assertAlmostEqual(mix.mixture_mean, 4.0, places=12)
        # Within = 1.0, between = ((2-4)^2 + 0 + (6-4)^2)/3 = 8/3
        self.assertAlmostEqual(mix.mixture_variance, 1.0 + 8.0 / 3.0, places=12)
        rng = np.random.default_rng(12345)
        draws = mix.sample(200_000, rng)
        self.assertAlmostEqual(float(np.mean(draws)), mix.mixture_mean, delta=0.03)
        self.assertAlmostEqual(float(np.var(draws)), mix.mixture_variance, delta=0.08)

    def test_complementary_specialists_beat_single_model(self) -> None:
        syn = build_example_two_specialist_dataset()
        sel = select_specialists(syn, alpha=1e-4, c_w=0.01, rho=1.0)
        self.assertEqual(sel.name_a, "Synthetic-Specialist-A")
        self.assertEqual(sel.name_b, "Synthetic-Specialist-B")
        _, _, single_lb = single_model_lower_bound(syn, alpha=1e-4, c_w=0.01, rho=1.0)
        self.assertLess(sel.lower_bound_total, single_lb)

    def test_recovered_mu_math_specialist_matrices(self) -> None:
        xlsx = ROOT / "data" / "recovered" / "mu_math_18_model_10_repeat_summary_latency.xlsx"
        if not xlsx.exists():
            self.skipTest("Recovered workbook not present.")
        ds = load_mu_math_xlsx(xlsx)
        self.assertEqual(len(ds), 18)

        # Verify exact specialist regimes from recovered Excel matrices
        for cw, expected_pair in [
            (0.001, ("Mistral Small 3.2 24B", "Mistral Small 3.2 24B")),
            (0.005, ("Mistral Small 3.2 24B", "Mistral Small 3.2 24B")),
            (0.01,  ("Gemini 2.5 Flash", "Gemini 3 Flash Preview")),
            (0.03,  ("Gemini 2.5 Flash", "Gemini 3 Flash Preview")),
            (0.05,  ("Gemini 3 Flash Preview", "Gemini 3 Flash Preview")),
            (1.2,   ("Gemini 3 Flash Preview", "Gemini 3 Flash Preview")),
        ]:
            sel = select_specialists(ds, alpha=1e-4, c_w=cw, rho=1.0)
            self.assertEqual((sel.name_a, sel.name_b), expected_pair)

        # Verify rho=1.4 alpha-dependent transition (x=1 -> (2.5, 3), x=2..10 -> (3, 3))
        sel_x1 = select_specialists(ds, alpha=1e-1, c_w=0.01, rho=1.4)
        sel_x2 = select_specialists(ds, alpha=1e-2, c_w=0.01, rho=1.4)
        self.assertEqual((sel_x1.name_a, sel_x1.name_b), ("Gemini 2.5 Flash", "Gemini 3 Flash Preview"))
        self.assertEqual((sel_x2.name_a, sel_x2.name_b), ("Gemini 3 Flash Preview", "Gemini 3 Flash Preview"))

    def test_invalid_model_spec_rejected(self) -> None:
        with self.assertRaises(ValueError):
            ModelSpec(1, "Bad", "bad", 0.5, 0.8, 0.1, 1.0)
        with self.assertRaises(ValueError):
            ModelSpec(1, "Bad", "bad", 0.8, 0.8, -0.1, 1.0)


if __name__ == "__main__":
    unittest.main()
