"""Reproducible numerical framework for cost-efficient adaptive LLM orchestration.

This package is a clean-room reconstruction of the numerical study in:
    G. Li, J. Liang, M. Liu, Y. Lei, S. Jasin, F. Yang, and P. Baxi,
    "Sequential Sampling for Binary Classification: Two LLMs are (Almost) All You Need"
    (arXiv:2604.01086, 2026).

It implements Bayesian sequential inference, moment-matched Gamma-mixture waiting-time
reconstruction, specialist selection, pathwise Monte Carlo simulation, 1D linear
Bellman dynamic programming (rho = 1), and 2D augmented-state nonlinear Bellman
dynamic programming (rho >= 1).
"""

from .model_statistics import ModelSpec, ModelDataset
from .likelihood import (
    stopping_threshold,
    llr_increments,
    posterior_prob_a,
    predictive_prob_a,
)
from .information_rates import (
    kl_information_rates,
    efficiency_ratios,
    compute_model_information_table,
)
from .specialist_selection import (
    select_specialists,
    asymptotic_lower_bound,
    single_model_lower_bound,
)
from .waiting_time import (
    gamma_moment_match,
    GammaMixtureLatency,
)
from .monte_carlo import (
    MonteCarloResult,
    PairedDecompositionResult,
    simulate_policy_monte_carlo,
    paired_jensen_decomposition,
)

__all__ = [
    "ModelSpec",
    "ModelDataset",
    "stopping_threshold",
    "llr_increments",
    "posterior_prob_a",
    "predictive_prob_a",
    "kl_information_rates",
    "efficiency_ratios",
    "compute_model_information_table",
    "select_specialists",
    "asymptotic_lower_bound",
    "single_model_lower_bound",
    "gamma_moment_match",
    "GammaMixtureLatency",
    "MonteCarloResult",
    "PairedDecompositionResult",
    "simulate_policy_monte_carlo",
    "paired_jensen_decomposition",
]

__version__ = "1.1.0"
