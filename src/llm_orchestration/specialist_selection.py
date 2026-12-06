"""Specialist selection and asymptotic lower-bound benchmarks (Propositions 1-4)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple
import numpy as np

from .information_rates import efficiency_ratios
from .likelihood import stopping_boundaries
from .model_statistics import ModelDataset


@dataclass(frozen=True)
class SpecialistSelectionResult:
    """Result of selecting A- and B-specialists for a given (alpha, c_w, rho) setting."""

    index_a: int
    index_b: int
    name_a: str
    name_b: str
    score_a: float
    score_b: float
    lower_bound_total: float
    alpha: float
    c_w: float
    rho: float
    prior_a: float
    c0: float


def _hypothesis_objective(
    budget: float,
    kappa: np.ndarray,
    eta: np.ndarray,
    c_w: float,
    rho: float,
) -> np.ndarray:
    """Evaluate S * kappa_j + c_w * (S * eta_j)^rho for all candidate models."""
    s = max(float(budget), 0.0)
    return s * kappa + c_w * np.power(s * eta, rho)


def select_specialists(
    dataset: ModelDataset,
    alpha: float,
    c_w: float,
    rho: float = 1.0,
    prior_a: float = 0.5,
    c0: float = 0.0,
) -> SpecialistSelectionResult:
    """Select optimal A- and B-specialists according to Proposition 4 & Section 7.

    Using the manuscript's numerical convention c0 = 0 and symmetric prior (prior_a = 0.5):
        j_theta^* in argmin_j { H_alpha * c_j / I_{j,theta} + C_w * (H_alpha * mu_j / I_{j,theta})^rho }.

    When rho = 1, H_alpha factors out linearly and specialist indices are invariant to alpha.
    When rho > 1, specialist indices depend jointly on (alpha, c_w, rho).
    """
    if c_w < 0.0:
        raise ValueError(f"c_w={c_w} must be >= 0.")
    if rho < 1.0:
        raise ValueError(f"rho={rho} must be >= 1.0.")

    a_alpha, b_alpha = stopping_boundaries(alpha, prior_a=prior_a)
    s_a = max(a_alpha - c0, 0.0)
    s_b = max(b_alpha - c0, 0.0)

    kappa_a, kappa_b, eta_a, eta_b = efficiency_ratios(dataset)
    obj_a = _hypothesis_objective(s_a, kappa_a, eta_a, c_w=c_w, rho=rho)
    obj_b = _hypothesis_objective(s_b, kappa_b, eta_b, c_w=c_w, rho=rho)

    idx_a = int(np.argmin(obj_a))
    idx_b = int(np.argmin(obj_b))
    score_a = float(obj_a[idx_a])
    score_b = float(obj_b[idx_b])
    lb_total = prior_a * score_a + (1.0 - prior_a) * score_b

    return SpecialistSelectionResult(
        index_a=idx_a,
        index_b=idx_b,
        name_a=dataset[idx_a].name,
        name_b=dataset[idx_b].name,
        score_a=score_a,
        score_b=score_b,
        lower_bound_total=lb_total,
        alpha=alpha,
        c_w=c_w,
        rho=rho,
        prior_a=prior_a,
        c0=c0,
    )


def asymptotic_lower_bound(
    dataset: ModelDataset,
    alpha: float,
    c_w: float,
    rho: float = 1.0,
    prior_a: float = 0.5,
    c0: float = 0.0,
) -> float:
    """Compute the vertex-optimum asymptotic lower bound Psi_alpha."""
    return select_specialists(
        dataset=dataset, alpha=alpha, c_w=c_w, rho=rho, prior_a=prior_a, c0=c0
    ).lower_bound_total


def single_model_lower_bound(
    dataset: ModelDataset,
    alpha: float,
    c_w: float,
    rho: float = 1.0,
    prior_a: float = 0.5,
    c0: float = 0.0,
) -> Tuple[int, str, float]:
    """Compute the best single-LLM lower bound Psi_alpha^(1) across all models."""
    a_alpha, b_alpha = stopping_boundaries(alpha, prior_a=prior_a)
    s_a = max(a_alpha - c0, 0.0)
    s_b = max(b_alpha - c0, 0.0)
    kappa_a, kappa_b, eta_a, eta_b = efficiency_ratios(dataset)
    obj_a = _hypothesis_objective(s_a, kappa_a, eta_a, c_w=c_w, rho=rho)
    obj_b = _hypothesis_objective(s_b, kappa_b, eta_b, c_w=c_w, rho=rho)
    totals = prior_a * obj_a + (1.0 - prior_a) * obj_b
    best_idx = int(np.argmin(totals))
    return best_idx, dataset[best_idx].name, float(totals[best_idx])
