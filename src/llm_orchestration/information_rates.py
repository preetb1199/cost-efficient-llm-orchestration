"""Kullback-Leibler information rates and per-nat efficiency ratios."""

from __future__ import annotations

from typing import Dict, List, Tuple
import numpy as np

from .likelihood import llr_increments
from .model_statistics import ModelDataset


def kl_information_rates(
    gamma_a: np.ndarray | float,
    gamma_b: np.ndarray | float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute KL information rates (I_A, I_B) in nats per query.

    I_{j,A} = E_A[ell_j(Y)] = gamma_{j,A} ell_j(A) + (1 - gamma_{j,A}) ell_j(B) > 0
    I_{j,B} = -E_B[ell_j(Y)] = -(gamma_{j,B} ell_j(B) + (1 - gamma_{j,B}) ell_j(A)) > 0
    """
    ga = np.asarray(gamma_a, dtype=np.float64)
    gb = np.asarray(gamma_b, dtype=np.float64)
    ell_a, ell_b = llr_increments(ga, gb)
    i_a = ga * ell_a + (1.0 - ga) * ell_b
    i_b = -(gb * ell_b + (1.0 - gb) * ell_a)
    return i_a, i_b


def efficiency_ratios(
    dataset: ModelDataset,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute cost-per-nat (kappa_A, kappa_B) and latency-per-nat (eta_A, eta_B)."""
    i_a, i_b = kl_information_rates(dataset.gamma_a, dataset.gamma_b)
    kappa_a = dataset.cost_cents / i_a
    kappa_b = dataset.cost_cents / i_b
    eta_a = dataset.mean_latency_s / i_a
    eta_b = dataset.mean_latency_s / i_b
    return kappa_a, kappa_b, eta_a, eta_b


def compute_model_information_table(dataset: ModelDataset) -> List[Dict[str, float | str | int]]:
    """Return structured per-model information-rate and efficiency diagnostics."""
    ell_a, ell_b = llr_increments(dataset.gamma_a, dataset.gamma_b)
    i_a, i_b = kl_information_rates(dataset.gamma_a, dataset.gamma_b)
    kappa_a, kappa_b, eta_a, eta_b = efficiency_ratios(dataset)
    rows: List[Dict[str, float | str | int]] = []
    for idx, m in enumerate(dataset.models):
        rows.append(
            {
                "rank": m.rank,
                "name": m.name,
                "gamma_a": m.gamma_a,
                "gamma_b": m.gamma_b,
                "cost_cents": m.cost_cents,
                "mean_latency_s": m.mean_latency_s,
                "ell_a": float(ell_a[idx]),
                "ell_b": float(ell_b[idx]),
                "I_A": float(i_a[idx]),
                "I_B": float(i_b[idx]),
                "kappa_A": float(kappa_a[idx]),
                "kappa_B": float(kappa_b[idx]),
                "eta_A": float(eta_a[idx]),
                "eta_B": float(eta_b[idx]),
            }
        )
    return rows
