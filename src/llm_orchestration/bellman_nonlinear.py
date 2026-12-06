"""Solver B: 2D Augmented-State Nonlinear Bellman Benchmark (rho >= 1).

Implements the transformed zero-terminal incremental waiting-cost recursion
from Appendix E.2 of Li et al. (2026):

    U_alpha(L, w) = min_{j in [M]} {
        c_j + C_w * [(w + mu_j)^rho - w^rho]
        + q_j(L) * U_alpha(L + ell_j(A), w + mu_j)
        + (1 - q_j(L)) * U_alpha(L + ell_j(B), w + mu_j)
    },   -B_alpha < L < A_alpha,

with U_alpha(L, w) = 0 on and beyond the stopping boundaries L <= -B_alpha and
L >= A_alpha. This formulation eliminates double-counting of g(w) = C_w w^rho.

Default manuscript discretization (Appendix E.2):
- LLR grid: `num_l = 4001` uniform points on [-H_alpha, H_alpha] (includes -H_alpha,
  0, and +H_alpha exactly under symmetric priors).
- Waiting-time grid: `delta_w = 0.125` s up to `w_max = 500.0` s (`num_w = 4001`).

Important scientific caveat: Because this solver replaces stochastic query latencies
T_{j,t} with deterministic means mu_j, it is a deterministic-latency Bellman
benchmark (not the exact optimal policy for stochastic latencies when rho > 1).

Execution backends:
- `backend="auto"`: automatically compiles `_fast_kernels.c` once via `clang`/`gcc`
  (loaded via `ctypes`) for ~100x faster backward induction (~0.25 s per 4001x4001
  grid!), falling back cleanly to pure vectorized NumPy if no C compiler is present.
- `backend="numpy"`: pure NumPy reference implementation (used in unit tests to verify
  machine-precision equivalence with the C kernel).
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Literal, Optional
import numpy as np

from .bellman_linear import solve_linear_bellman
from .likelihood import llr_increments, predictive_prob_a, stopping_boundaries
from .model_statistics import ModelDataset

_C_LIB_CACHE: Optional[ctypes.CDLL] = None


@dataclass(frozen=True)
class NonlinearBellmanResult:
    """Output of the 2D augmented-state nonlinear Bellman solver."""

    value_at_zero: float
    llr_grid: np.ndarray
    value_w0_grid: np.ndarray
    optimal_action_w0: np.ndarray
    delta_l: float
    delta_w: float
    w_max: float
    num_l: int
    num_w: int
    alpha: float
    c_w: float
    rho: float
    prior_a: float
    backend_used: str
    tail_boundary: str


def _load_c_kernel() -> Optional[ctypes.CDLL]:
    """Compile (if needed) and load the optional C backward-induction shared library."""
    global _C_LIB_CACHE
    if _C_LIB_CACHE is not None:
        return _C_LIB_CACHE

    src = Path(__file__).with_name("_fast_kernels.c")
    if not src.exists():
        return None

    compiler = shutil.which("clang") or shutil.which("gcc")
    if compiler is None:
        return None

    cache_dir = Path(tempfile.gettempdir()) / "llm_orchestration_kernels"
    cache_dir.mkdir(parents=True, exist_ok=True)
    lib_path = cache_dir / f"_fast_kernels_{int(src.stat().st_mtime)}.so"

    if not lib_path.exists():
        cmd = [compiler, "-O3", "-shared", "-fPIC", str(src), "-lm", "-o", str(lib_path)]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            return None

    lib = ctypes.CDLL(str(lib_path))
    lib.solve_nonlinear_bellman_c.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.solve_nonlinear_bellman_c.restype = None
    _C_LIB_CACHE = lib
    return lib


def solve_nonlinear_bellman(
    dataset: ModelDataset,
    alpha: float,
    c_w: float,
    rho: float,
    prior_a: float = 0.5,
    num_l: int = 4001,
    delta_w: float = 0.125,
    w_max: float = 500.0,
    tail_boundary: Literal["tangent_1d", "zero"] = "tangent_1d",
    backend: Literal["auto", "c", "numpy"] = "auto",
) -> NonlinearBellmanResult:
    """Solve the 2D augmented-state deterministic-latency Bellman equation.

    Args:
        dataset: Validated ModelDataset of candidate LLMs.
        alpha: Posterior error probability threshold in (0, 0.5).
        c_w: Waiting-cost scale factor (cents / s^rho).
        rho: Waiting-cost curvature exponent (>= 1.0).
        prior_a: Prior probability P(theta = A), default 0.5.
        num_l: Number of uniform LLR grid points on [-B_alpha, A_alpha] (default 4001).
        delta_w: Waiting-time grid spacing in seconds (default 0.125 s).
        w_max: Waiting-time grid truncation ceiling in seconds (default 500.0 s).
        tail_boundary: Boundary initialization for U(L, w_max):
            - "tangent_1d": initializes U(L, w_max) with the 1D linear Bellman solution
              at local marginal waiting rate c_w * rho * w_max^(rho - 1), ensuring exact
              consistency when rho = 1 even for small w_max.
            - "zero": initializes U(L, w_max) = 0.
        backend: "auto" (C if available else NumPy), "c", or "numpy".
    """
    if c_w < 0.0:
        raise ValueError(f"c_w must be >= 0; got {c_w}.")
    if rho < 1.0:
        raise ValueError(f"rho must be >= 1.0; got {rho}.")
    if num_l < 5:
        raise ValueError(f"num_l must be >= 5; got {num_l}.")
    if delta_w <= 0.0 or w_max <= delta_w:
        raise ValueError("Require 0 < delta_w < w_max.")

    a_alpha, b_alpha = stopping_boundaries(alpha, prior_a=prior_a)
    llr_grid = np.linspace(-b_alpha, a_alpha, num_l, dtype=np.float64)
    dl = float(llr_grid[1] - llr_grid[0])
    inv_dl = 1.0 / dl
    x_min = float(llr_grid[0])

    n_w = int(round(w_max / delta_w)) + 1
    w_max_actual = float((n_w - 1) * delta_w)

    interior = llr_grid[1:-1]
    n_int = interior.size
    m_models = len(dataset)

    ell_a, ell_b = llr_increments(dataset.gamma_a, dataset.gamma_b)
    cost_cents = np.ascontiguousarray(dataset.cost_cents, dtype=np.float64)
    mu_s = np.ascontiguousarray(dataset.mean_latency_s, dtype=np.float64)

    q_mat = np.ascontiguousarray(
        predictive_prob_a(
            interior[None, :],
            dataset.gamma_a[:, None],
            dataset.gamma_b[:, None],
            prior_a=prior_a,
        ),
        dtype=np.float64,
    )

    def _precompute_l_interp(targets: np.ndarray):
        pos = (targets - x_min) * inv_dl
        inside = (pos > 0.0) & (pos < (num_l - 1))
        idx = np.clip(np.floor(pos).astype(np.int32), 0, num_l - 2)
        frac = np.where(inside, pos - idx, 0.0)
        w0 = np.ascontiguousarray(np.where(inside, 1.0 - frac, 0.0), dtype=np.float64)
        w1 = np.ascontiguousarray(np.where(inside, frac, 0.0), dtype=np.float64)
        return np.ascontiguousarray(idx, dtype=np.int32), w0, w1

    idx_a, w0_a, w1_a = _precompute_l_interp(interior[None, :] + ell_a[:, None])
    idx_b, w0_b, w1_b = _precompute_l_interp(interior[None, :] + ell_b[:, None])

    u_grid = np.zeros((n_w, num_l), dtype=np.float64)

    if tail_boundary == "tangent_1d":
        marginal_cw = c_w * rho * (w_max_actual ** (rho - 1.0)) if rho > 1.0 else c_w
        tail_res = solve_linear_bellman(
            dataset=dataset,
            alpha=alpha,
            c_w=marginal_cw,
            prior_a=prior_a,
            num_points=num_l,
            tol=1e-9,
        )
        u_grid[-1, :] = tail_res.value_grid
    elif tail_boundary == "zero":
        u_grid[-1, :] = 0.0
    else:
        raise ValueError(f"Unknown tail_boundary='{tail_boundary}'.")

    action_w0 = np.full(num_l, -1, dtype=np.int32)

    use_c = False
    c_lib: Optional[ctypes.CDLL] = None
    if backend in ("auto", "c") and m_models <= 128:
        c_lib = _load_c_kernel()
        if c_lib is not None:
            use_c = True
        elif backend == "c":
            raise RuntimeError("Requested backend='c', but C kernel could not be compiled/loaded.")

    if use_c and c_lib is not None:
        c_lib.solve_nonlinear_bellman_c(
            num_l,
            n_w,
            m_models,
            delta_w,
            c_w,
            rho,
            cost_cents.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            mu_s.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            q_mat.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            idx_a.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            w0_a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            w1_a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            idx_b.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            w0_b.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            w1_b.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            u_grid.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            action_w0.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        backend_used = "c"
    else:
        # Pure vectorized NumPy backward induction (exact mathematical match to C kernel)
        inv_dw = 1.0 / delta_w
        max_iw = n_w - 1
        one_minus_q = 1.0 - q_mat
        shifts = mu_s * inv_dw

        for iw in range(n_w - 2, -1, -1):
            w_val = iw * delta_w
            w_pow = w_val if rho == 1.0 else (w_val ** rho)
            best = np.full(n_int, np.inf, dtype=np.float64)
            best_act = np.zeros(n_int, dtype=np.int32)

            for j in range(m_models):
                w_next = w_val + mu_s[j]
                inc_w = mu_s[j] if rho == 1.0 else ((w_next ** rho) - w_pow)
                sc = cost_cents[j] + c_w * inc_w

                pos_w = iw + shifts[j]
                i0 = int(np.floor(pos_w))
                if i0 >= max_iw:
                    f_slice = u_grid[max_iw]
                else:
                    frac = pos_w - i0
                    f_slice = (1.0 - frac) * u_grid[i0] + frac * u_grid[i0 + 1]

                ua = w0_a[j] * f_slice[idx_a[j]] + w1_a[j] * f_slice[idx_a[j] + 1]
                ub = w0_b[j] * f_slice[idx_b[j]] + w1_b[j] * f_slice[idx_b[j] + 1]
                cand = sc + q_mat[j] * ua + one_minus_q[j] * ub

                if iw == 0:
                    better = cand < best
                    best = np.where(better, cand, best)
                    best_act = np.where(better, j, best_act)
                else:
                    best = np.minimum(best, cand)

            u_grid[iw, 1:-1] = best
            if iw == 0:
                action_w0[1:-1] = best_act

        backend_used = "numpy"

    u_w0 = u_grid[0].copy()
    # Evaluate U(0, 0) via exact linear interpolation on llr_grid
    pos0 = (0.0 - x_min) * inv_dl
    i0_l = int(np.floor(pos0))
    frac0 = pos0 - i0_l
    val_at_zero = float((1.0 - frac0) * u_w0[i0_l] + frac0 * u_w0[i0_l + 1])

    return NonlinearBellmanResult(
        value_at_zero=val_at_zero,
        llr_grid=llr_grid,
        value_w0_grid=u_w0,
        optimal_action_w0=action_w0,
        delta_l=dl,
        delta_w=delta_w,
        w_max=w_max_actual,
        num_l=num_l,
        num_w=n_w,
        alpha=alpha,
        c_w=c_w,
        rho=rho,
        prior_a=prior_a,
        backend_used=backend_used,
        tail_boundary=tail_boundary,
    )
