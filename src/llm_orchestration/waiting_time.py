"""Moment-matched Gamma-mixture waiting-time reconstruction (Appendix E.1).

Reconstructs each LLM's query-level latency distribution as an equally weighted
mixture of R Gamma distributions (R = 10 in the mu-MATH study), each moment-matched
to the empirical mean mu_{j,r} and variance v_{j,r} of experimental repeat r:

    shape k_{j,r} = mu_{j,r}^2 / v_{j,r},    scale theta_{j,r} = v_{j,r} / mu_{j,r}.

Zero-variance repeats (v_{j,r} == 0) are handled explicitly as deterministic point
masses at mu_{j,r}, and invalid inputs raise ValueError immediately.

Theoretical note (Appendix E.1): Untruncated Gamma distributions have exponential
(sub-exponential, not sub-Gaussian) right tails; thus Monte Carlo experiments using
this reconstruction serve as an empirical robustness evaluation beyond the strict
sub-Gaussian waiting-time assumption (Assumption 2) of the asymptotic proofs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Tuple
import numpy as np


def gamma_moment_match(mean: float, variance: float) -> Tuple[float, float]:
    """Return (shape, scale) for Gamma(shape, scale) with given mean and variance.

    If variance == 0.0, returns (np.inf, 0.0) to signify a deterministic point mass
    at `mean` (handled explicitly during sampling).
    """
    if mean <= 0.0 or not np.isfinite(mean):
        raise ValueError(f"Gamma moment matching requires finite mean > 0; got {mean}.")
    if variance < 0.0 or not np.isfinite(variance):
        raise ValueError(
            f"Gamma moment matching requires finite variance >= 0; got {variance}."
        )
    if variance == 0.0:
        return (float("inf"), 0.0)
    shape = (mean * mean) / variance
    scale = variance / mean
    return shape, scale


@dataclass(frozen=True)
class GammaMixtureLatency:
    """Equally weighted R-component moment-matched Gamma mixture for one LLM."""

    means: np.ndarray
    variances: np.ndarray
    shapes: np.ndarray
    scales: np.ndarray
    is_deterministic: np.ndarray

    @classmethod
    def from_repeat_moments(
        cls, means: Sequence[float], variances: Sequence[float]
    ) -> "GammaMixtureLatency":
        m_arr = np.asarray(means, dtype=np.float64)
        v_arr = np.asarray(variances, dtype=np.float64)
        if m_arr.ndim != 1 or m_arr.shape != v_arr.shape or m_arr.size == 0:
            raise ValueError("means and variances must be non-empty 1D arrays of equal length.")
        shapes = np.empty_like(m_arr)
        scales = np.empty_like(m_arr)
        is_det = np.zeros(m_arr.size, dtype=bool)
        for i, (mu, var) in enumerate(zip(m_arr, v_arr)):
            k, th = gamma_moment_match(float(mu), float(var))
            shapes[i] = k
            scales[i] = th
            is_det[i] = np.isinf(k)
        return cls(
            means=m_arr,
            variances=v_arr,
            shapes=shapes,
            scales=scales,
            is_deterministic=is_det,
        )

    @property
    def num_components(self) -> int:
        return int(self.means.size)

    @property
    def mixture_mean(self) -> float:
        """Exact mixture mean E[T] = (1/R) sum_r mu_r."""
        return float(np.mean(self.means))

    @property
    def mixture_variance(self) -> float:
        """Exact mixture variance by law of total variance: E[v_r] + Var(mu_r)."""
        within = float(np.mean(self.variances))
        between = float(np.var(self.means, ddof=0))
        return within + between

    def sample(self, size: int, rng: np.random.Generator) -> np.ndarray:
        """Draw `size` i.i.d. waiting times from the equally weighted Gamma mixture."""
        if size <= 0:
            return np.empty(0, dtype=np.float64)
        comp = rng.integers(0, self.num_components, size=size)
        out = np.empty(size, dtype=np.float64)
        det_mask = self.is_deterministic[comp]
        if np.any(det_mask):
            out[det_mask] = self.means[comp[det_mask]]
        stoch_mask = ~det_mask
        if np.any(stoch_mask):
            c_s = comp[stoch_mask]
            out[stoch_mask] = rng.gamma(shape=self.shapes[c_s], scale=self.scales[c_s])
        return out
