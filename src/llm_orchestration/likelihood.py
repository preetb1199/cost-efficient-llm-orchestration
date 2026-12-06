"""Bayesian log-likelihood ratio (LLR) updates, posteriors, and stopping boundaries.

All logarithms use the natural logarithm (base e, nats), matching Li et al. (2026).
Numerically stable formulations (`log1p`, clipped logistic) ensure full precision
for stringent error tolerances down to alpha = 1e-10 and smaller.
"""

from __future__ import annotations

import math
from typing import Tuple
import numpy as np


def stopping_threshold(alpha: float) -> float:
    """Compute symmetric LLR stopping threshold H_alpha = ln((1 - alpha) / alpha).

    Uses `math.log1p(-alpha) - math.log(alpha)` to avoid precision loss when
    alpha << 1 (e.g., alpha = 1e-10).
    """
    if not (0.0 < alpha < 0.5):
        raise ValueError(f"alpha={alpha} must lie strictly in (0, 0.5).")
    return math.log1p(-alpha) - math.log(alpha)


def prior_log_odds(prior_a: float = 0.5) -> float:
    """Return prior log-odds delta = ln(xi_A / (1 - xi_A))."""
    if not (0.0 < prior_a < 1.0):
        raise ValueError(f"prior_a={prior_a} must lie strictly in (0, 1).")
    return math.log(prior_a) - math.log1p(-prior_a)


def stopping_boundaries(alpha: float, prior_a: float = 0.5) -> Tuple[float, float]:
    """Return (A_alpha, B_alpha) where stopping occurs when L >= A_alpha or L <= -B_alpha.

    By Lemma 1 of Li et al. (2026):
        A_alpha = H_alpha - delta,  B_alpha = H_alpha + delta.
    Under symmetric prior (prior_a = 0.5, delta = 0), A_alpha = B_alpha = H_alpha.
    """
    h_alpha = stopping_threshold(alpha)
    delta = prior_log_odds(prior_a)
    return h_alpha - delta, h_alpha + delta


def llr_increments(
    gamma_a: np.ndarray | float,
    gamma_b: np.ndarray | float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute single-query LLR increments (ell_A, ell_B) in nats.

    ell_j(A) = ln(gamma_{j,A} / (1 - gamma_{j,B})) > 0
    ell_j(B) = ln((1 - gamma_{j,A}) / gamma_{j,B}) < 0
    """
    ga = np.asarray(gamma_a, dtype=np.float64)
    gb = np.asarray(gamma_b, dtype=np.float64)
    if np.any((ga <= 0.5) | (ga >= 1.0)) or np.any((gb <= 0.5) | (gb >= 1.0)):
        raise ValueError("gamma_a and gamma_b must lie strictly in (0.5, 1.0).")
    ell_a = np.log(ga) - np.log1p(-gb)
    ell_b = np.log1p(-ga) - np.log(gb)
    return ell_a, ell_b


def posterior_prob_a(llr: np.ndarray | float, prior_a: float = 0.5) -> np.ndarray:
    """Compute posterior P(theta = A | L) = sigmoid(delta + L) stably without overflow."""
    delta = prior_log_odds(prior_a)
    z = np.asarray(llr, dtype=np.float64) + delta
    # Numerically stable logistic function
    out = np.empty_like(z, dtype=np.float64)
    pos = z >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def predictive_prob_a(
    llr: np.ndarray | float,
    gamma_a: np.ndarray | float,
    gamma_b: np.ndarray | float,
    prior_a: float = 0.5,
) -> np.ndarray:
    """Compute predictive probability q_j(L) = P(Y_t = A | L_{t-1} = L, j_t = j).

    q_j(L) = p_A(L) * gamma_{j,A} + (1 - p_A(L)) * (1 - gamma_{j,B}).
    """
    p_a = posterior_prob_a(llr, prior_a=prior_a)
    ga = np.asarray(gamma_a, dtype=np.float64)
    gb = np.asarray(gamma_b, dtype=np.float64)
    return p_a * ga + (1.0 - p_a) * (1.0 - gb)
