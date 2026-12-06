"""Solver A: 1D Linear Bellman Dynamic Programming Benchmark (rho = 1).

Implements Eq. (eq:one-dimensional-bellman) in Appendix E.2 of Li et al. (2026):
    U_alpha(L) = min_{j in [M]} {
        c_j + C_w * mu_j
        + q_j(L) * U_alpha(L + ell_j(A))
        + (1 - q_j(L)) * U_alpha(L + ell_j(B))
    },   -B_alpha < L < A_alpha,

with terminal boundary U_alpha(L) = 0 for L >= A_alpha or L <= -B_alpha.

Grid design:
- Uniform LLR grid on [-B_alpha, A_alpha] with spacing `delta_l = 0.0025` (default),
  ensuring exact placement of both stopping boundaries and exact inclusion of L = 0
  under symmetric priors (prior_a = 0.5).
- Piecewise-linear interpolation onto off-grid transition states L + ell_j(Y), with
  strict zero value outside the continuation interval (-B_alpha, A_alpha).
- Solves via monotone value iteration (or accelerated Gauss-Seidel / policy evaluation)
  until ||U^(k+1) - U^(k)||_inf < tol.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional
import numpy as np

from .likelihood import llr_increments, predictive_prob_a, stopping_boundaries
from .model_statistics import ModelDataset


@dataclass(frozen=True)
class LinearBellmanResult:
    """Output of the 1D linear Bellman dynamic programming solver."""

    value_at_zero: float
    llr_grid: np.ndarray
    value_grid: np.ndarray
    optimal_action_grid: np.ndarray
    delta_l_actual: float
    num_grid_points: int
    iterations: int
    max_diff: float
    converged: bool
    alpha: float
    c_w: float
    prior_a: float


def build_symmetric_llr_grid(
    a_alpha: float,
    b_alpha: float,
    delta_l: float = 0.0025,
    num_points: Optional[int] = None,
) -> np.ndarray:
    """Build uniform LLR grid covering [-b_alpha, a_alpha] with L = 0 included when symmetric."""
    if num_points is not None:
        if num_points < 5:
            raise ValueError("num_points must be >= 5.")
        return np.linspace(-b_alpha, a_alpha, num_points, dtype=np.float64)

    if delta_l <= 0.0:
        raise ValueError(f"delta_l must be positive; got {delta_l}.")

    if abs(a_alpha - b_alpha) < 1e-14:
        # Exact symmetric grid including -H_alpha, 0, +H_alpha
        n_half = max(int(round(a_alpha / delta_l)), 2)
        return np.linspace(-a_alpha, a_alpha, 2 * n_half + 1, dtype=np.float64)

    n_steps = max(int(math.ceil((a_alpha + b_alpha) / delta_l)), 4)
    return np.linspace(-b_alpha, a_alpha, n_steps + 1, dtype=np.float64)


def _interp_1d_zero_outside(
    u: np.ndarray,
    x_min: float,
    inv_dx: float,
    n_pts: int,
    x_query: np.ndarray,
) -> np.ndarray:
    """Vectorized piecewise-linear interpolation with strict 0 outside (x_min, x_max)."""
    pos = (x_query - x_min) * inv_dx
    inside = (pos > 0.0) & (pos < (n_pts - 1))
    out = np.zeros_like(x_query, dtype=np.float64)
    if not np.any(inside):
        return out
    p_in = pos[inside]
    idx = np.floor(p_in).astype(np.int64)
    # Clamp idx safely for floating-point edge near n_pts - 1
    idx = np.minimum(idx, n_pts - 2)
    frac = p_in - idx
    out[inside] = (1.0 - frac) * u[idx] + frac * u[idx + 1]
    return out


def solve_linear_bellman(
    dataset: ModelDataset,
    alpha: float,
    c_w: float,
    prior_a: float = 0.5,
    delta_l: float = 0.0025,
    num_points: Optional[int] = None,
    tol: float = 1e-9,
    max_iter: int = 5000,
) -> LinearBellmanResult:
    """Solve the 1D linear Bellman equation (rho = 1) via value iteration.

    Args:
        dataset: Validated ModelDataset of candidate LLMs.
        alpha: Posterior error probability threshold in (0, 0.5).
        c_w: Linear waiting-cost weight (cents / s).
        prior_a: Prior probability P(theta = A), default 0.5.
        delta_l: Target LLR grid spacing (default 0.0025 per Appendix E.2).
        num_points: Optional exact grid point count overriding `delta_l`.
        tol: L-infinity convergence tolerance on value iteration.
        max_iter: Maximum number of Bellman backup sweeps.
    """
    if c_w < 0.0:
        raise ValueError(f"c_w must be >= 0; got {c_w}.")

    a_alpha, b_alpha = stopping_boundaries(alpha, prior_a=prior_a)
    grid = build_symmetric_llr_grid(a_alpha, b_alpha, delta_l=delta_l, num_points=num_points)
    n_pts = int(grid.size)
    dx = float(grid[1] - grid[0])
    inv_dx = 1.0 / dx
    x_min = float(grid[0])

    # Interior continuation indices: 1 .. n_pts - 2 (endpoints are strict stopping states)
    interior = grid[1:-1]
    n_int = interior.size
    m_models = len(dataset)

    ell_a, ell_b = llr_increments(dataset.gamma_a, dataset.gamma_b)
    step_cost = dataset.cost_cents + c_w * dataset.mean_latency_s  # shape (M,)

    # Precompute predictive probabilities q_j(L) and interpolation indices/weights
    # Shapes: (M, n_int)
    q_mat = predictive_prob_a(
        interior[None, :],
        dataset.gamma_a[:, None],
        dataset.gamma_b[:, None],
        prior_a=prior_a,
    )
    one_minus_q = 1.0 - q_mat

    # Precompute exact linear interpolation tables for both transitions (huge speedup!)
    def _precompute_interp(targets: np.ndarray):
        pos = (targets - x_min) * inv_dx
        inside = (pos > 0.0) & (pos < (n_pts - 1))
        idx = np.clip(np.floor(pos).astype(np.int64), 0, n_pts - 2)
        frac = np.where(inside, pos - idx, 0.0)
        w0 = np.where(inside, 1.0 - frac, 0.0)
        w1 = np.where(inside, frac, 0.0)
        return idx, w0, w1

    idx_a, w0_a, w1_a = _precompute_interp(interior[None, :] + ell_a[:, None])
    idx_b, w0_b, w1_b = _precompute_interp(interior[None, :] + ell_b[:, None])

    u = np.zeros(n_pts, dtype=np.float64)
    u_new = np.zeros(n_pts, dtype=np.float64)
    opt_action = np.full(n_pts, -1, dtype=np.int32)

    converged = False
    max_diff = float("inf")
    it = 0

    for it in range(1, max_iter + 1):
        cont_a = w0_a * u[idx_a] + w1_a * u[idx_a + 1]
        cont_b = w0_b * u[idx_b] + w1_b * u[idx_b + 1]
        q_vals = step_cost[:, None] + q_mat * cont_a + one_minus_q * cont_b
        best_idx = np.argmin(q_vals, axis=0)
        best_val = q_vals[best_idx, np.arange(n_int)]

        u_new[0] = 0.0
        u_new[-1] = 0.0
        u_new[1:-1] = best_val

        max_diff = float(np.max(np.abs(u_new - u)))
        u[:] = u_new
        opt_action[1:-1] = best_idx

        if max_diff < tol:
            converged = True
            break

    # Evaluate U_alpha(0) directly (exact grid node when symmetric, linear interp otherwise)
    val_at_zero = float(_interp_1d_zero_outside(u, x_min, inv_dx, n_pts, np.array([0.0]))[0])

    return LinearBellmanResult(
        value_at_zero=val_at_zero,
        llr_grid=grid,
        value_grid=u,
        optimal_action_grid=opt_action,
        delta_l_actual=dx,
        num_grid_points=n_pts,
        iterations=it,
        max_diff=max_diff,
        converged=converged,
        alpha=alpha,
        c_w=c_w,
        prior_a=prior_a,
    )
