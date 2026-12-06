"""Vectorized pathwise Monte Carlo evaluator for sequential LLM sampling policies.

Faithfully implements Section 7 & Appendix E.1 of Li et al. (2026):
  1. Sample true hypothesis theta in {A, B} with P(theta=A) = prior_a.
  2. Initialize L = 0, C = 0, W = 0.
  3. While -B_alpha < L < A_alpha and step < max_steps:
       - Select model j = policy.choose_model(delta + L).
       - Sample binary output Y in {A, B} conditional on (theta, j).
       - Sample waiting time T from model j's latency distribution (either
         its 10-component moment-matched Gamma mixture or deterministic mu_j).
       - Update L += ell_j(Y), C += c_j, W += T.
  4. Apply nonlinear waiting penalty g(W) = C_w * W^rho ONCE to total realized W.

Safety guarantee: Unfinished paths hitting `max_steps` are NEVER silently discarded
or censored; `unfinished_paths` is always reported explicitly and raises an error
by default (`fail_on_unfinished=True`) unless explicitly overridden for diagnostics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional, Sequence
import numpy as np

from .likelihood import llr_increments, prior_log_odds, stopping_boundaries
from .model_statistics import ModelDataset
from .sequential_policy import TwoLLMPolicy
from .waiting_time import GammaMixtureLatency


@dataclass(frozen=True)
class MonteCarloResult:
    """Summary statistics from pathwise Monte Carlo policy evaluation."""

    mean_total_cost: float
    se_total_cost: float
    mean_query_cost: float
    se_query_cost: float
    mean_waiting_penalty: float
    se_waiting_penalty: float
    mean_waiting_time_s: float
    mean_queries: float
    empirical_error_rate: float
    n_paths: int
    unfinished_paths: int
    max_steps_reached: int
    seed: int
    latency_mode: str
    policy_a_name: str
    policy_b_name: str
    alpha: float
    c_w: float
    rho: float

    @property
    def ci95_half_width(self) -> float:
        return 1.959963984540054 * self.se_total_cost


@dataclass(frozen=True)
class PairedDecompositionResult:
    """Exact pathwise Common-Random-Numbers decomposition of Policy 2LLM cost."""

    mean_total_det: float
    se_total_det: float
    mean_total_gamma: float
    se_total_gamma: float
    mean_jensen_diff: float
    se_jensen_diff: float
    mean_queries: float
    empirical_error_rate: float
    n_paths: int
    unfinished_paths: int
    seed: int
    alpha: float
    c_w: float
    rho: float

    @property
    def jensen_ci95_half_width(self) -> float:
        return 1.959963984540054 * self.se_jensen_diff


class _WelfordBatchAccumulator:
    """Numerically stable parallel batch-merging Welford accumulator (Chan et al., 1979)."""

    __slots__ = ("count", "mean", "m2")

    def __init__(self) -> None:
        self.count: int = 0
        self.mean: float = 0.0
        self.m2: float = 0.0

    def update_batch(self, arr: np.ndarray) -> None:
        n_b = int(arr.size)
        if n_b == 0:
            return
        mean_b = float(np.mean(arr, dtype=np.float64))
        diff = arr - mean_b
        m2_b = float(np.dot(diff, diff))
        if self.count == 0:
            self.count = n_b
            self.mean = mean_b
            self.m2 = m2_b
            return
        n_a = self.count
        n_tot = n_a + n_b
        delta = mean_b - self.mean
        self.mean = self.mean + delta * (n_b / n_tot)
        self.m2 = self.m2 + m2_b + (delta * delta) * (n_a * n_b / n_tot)
        self.count = n_tot

    @property
    def variance(self) -> float:
        if self.count <= 1:
            return 0.0
        return max(self.m2 / (self.count - 1), 0.0)

    @property
    def standard_error(self) -> float:
        if self.count <= 1:
            return 0.0
        return float(np.sqrt(self.variance / self.count))


def _build_latency_samplers(
    dataset: ModelDataset,
    indices: Sequence[int],
    latency_mode: Literal["gamma_mixture", "deterministic"],
) -> dict[int, Optional[GammaMixtureLatency]]:
    samplers: dict[int, Optional[GammaMixtureLatency]] = {}
    for idx in set(indices):
        if latency_mode == "deterministic":
            samplers[idx] = None
        else:
            spec = dataset[idx]
            if spec.repeat_latency_means is None or spec.repeat_latency_vars is None:
                raise ValueError(
                    f"Model '{spec.name}' lacks repeat latency moments required for 'gamma_mixture' mode."
                )
            samplers[idx] = GammaMixtureLatency.from_repeat_moments(
                spec.repeat_latency_means, spec.repeat_latency_vars
            )
    return samplers


def simulate_policy_monte_carlo(
    dataset: ModelDataset,
    policy: TwoLLMPolicy,
    alpha: float,
    c_w: float,
    rho: float = 1.0,
    n_paths: int = 200_000,
    prior_a: float = 0.5,
    latency_mode: Literal["gamma_mixture", "deterministic"] = "gamma_mixture",
    seed: int = 20260401,
    batch_size: int = 100_000,
    max_steps: int = 10_000,
    fail_on_unfinished: bool = True,
) -> MonteCarloResult:
    """Run vectorized batched Monte Carlo simulation of a TwoLLMPolicy.

    Uses Welford / exact chunked sum & sum-of-squares accumulation so 1,000,000+ paths
    execute with bounded memory and full double-precision standard errors.
    """
    if n_paths <= 0:
        raise ValueError(f"n_paths must be positive; got {n_paths}.")
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive; got {batch_size}.")
    if max_steps <= 0:
        raise ValueError(f"max_steps must be positive; got {max_steps}.")

    a_alpha, b_alpha = stopping_boundaries(alpha, prior_a=prior_a)
    delta = prior_log_odds(prior_a)
    ell_a_all, ell_b_all = llr_increments(dataset.gamma_a, dataset.gamma_b)
    ga_all = dataset.gamma_a
    gb_all = dataset.gamma_b
    cost_all = dataset.cost_cents
    mu_all = dataset.mean_latency_s

    ia, ib = policy.index_a, policy.index_b
    samplers = _build_latency_samplers(dataset, [ia, ib], latency_mode)

    # Spawn independent streams for observations vs. latencies so deterministic
    # and gamma_mixture modes share exact Common Random Numbers on query trajectories.
    ss = np.random.SeedSequence(seed)
    child_obs, child_lat = ss.spawn(2)
    rng_obs = np.random.default_rng(child_obs)
    rng_lat = np.random.default_rng(child_lat)

    # Numerically stable Chan-Welford parallel batch accumulators
    acc_tot = _WelfordBatchAccumulator()
    acc_qc = _WelfordBatchAccumulator()
    acc_wp = _WelfordBatchAccumulator()
    sum_wait = 0.0
    sum_steps = 0.0
    total_errors = 0
    unfinished_total = 0
    max_steps_obs = 0

    remaining = n_paths
    while remaining > 0:
        m = min(batch_size, remaining)
        remaining -= m

        # True hypothesis: True => A, False => B
        theta_a = rng_obs.random(m) < prior_a
        llr = np.zeros(m, dtype=np.float64)
        q_cost = np.zeros(m, dtype=np.float64)
        wait_t = np.zeros(m, dtype=np.float64)
        steps = np.zeros(m, dtype=np.int32)

        # Exclude paths that already satisfy stopping at L = 0 (e.g., extreme asymmetric prior)
        active = np.arange(m, dtype=np.int64)
        still_open = (llr[active] < a_alpha) & (llr[active] > -b_alpha)
        active = active[still_open]
        step = 0

        # Active-set compaction loop: only processes paths still inside (-B_alpha, A_alpha)
        while active.size > 0 and step < max_steps:
            step += 1
            cur_llr = llr[active]
            use_a = (delta + cur_llr) >= policy.switch_threshold

            # Process A-specialist subset and B-specialist subset separately for maximum vector speed
            for mask_sel, j_idx in ((use_a, ia), (~use_a, ib)):
                if not np.any(mask_sel):
                    continue
                sub = active[mask_sel]
                n_sub = sub.size
                sub_theta_a = theta_a[sub]

                # Conditional probability of observing Y = A
                p_obs_a = np.where(sub_theta_a, ga_all[j_idx], 1.0 - gb_all[j_idx])
                obs_a = rng_obs.random(n_sub) < p_obs_a

                llr[sub] += np.where(obs_a, ell_a_all[j_idx], ell_b_all[j_idx])
                q_cost[sub] += cost_all[j_idx]

                if latency_mode == "deterministic":
                    wait_t[sub] += mu_all[j_idx]
                else:
                    sampler = samplers[j_idx]
                    assert sampler is not None
                    wait_t[sub] += sampler.sample(n_sub, rng_lat)

                steps[sub] += 1

            # Compact active indices
            still_open = (llr[active] < a_alpha) & (llr[active] > -b_alpha)
            active = active[still_open]

        if step > max_steps_obs:
            max_steps_obs = step

        if active.size > 0:
            unfinished_total += int(active.size)
            if fail_on_unfinished:
                raise RuntimeError(
                    f"Monte Carlo simulation did not terminate for {active.size}/{m} paths "
                    f"within max_steps={max_steps} (alpha={alpha}, c_w={c_w}, rho={rho})."
                )

        # Compute realized nonlinear penalty ONCE on total path waiting time W
        if rho == 1.0:
            w_pen = c_w * wait_t
        else:
            w_pen = c_w * np.power(wait_t, rho)
        tot_cost = q_cost + w_pen

        # Bayes-optimal terminal decision: A iff posterior log-odds (delta + L) >= 0
        dec_a = (delta + llr) >= 0.0
        errors = dec_a != theta_a

        acc_tot.update_batch(tot_cost)
        acc_qc.update_batch(q_cost)
        acc_wp.update_batch(w_pen)
        sum_wait += float(np.sum(wait_t))
        sum_steps += float(np.sum(steps))
        total_errors += int(np.sum(errors))

    n_f = float(n_paths)
    return MonteCarloResult(
        mean_total_cost=acc_tot.mean,
        se_total_cost=acc_tot.standard_error,
        mean_query_cost=acc_qc.mean,
        se_query_cost=acc_qc.standard_error,
        mean_waiting_penalty=acc_wp.mean,
        se_waiting_penalty=acc_wp.standard_error,
        mean_waiting_time_s=sum_wait / n_f,
        mean_queries=sum_steps / n_f,
        empirical_error_rate=total_errors / n_f,
        n_paths=n_paths,
        unfinished_paths=unfinished_total,
        max_steps_reached=max_steps_obs,
        seed=seed,
        latency_mode=latency_mode,
        policy_a_name=policy.name_a,
        policy_b_name=policy.name_b,
        alpha=alpha,
        c_w=c_w,
        rho=rho,
    )


def paired_jensen_decomposition(
    dataset: ModelDataset,
    policy: TwoLLMPolicy,
    alpha: float,
    c_w: float,
    rho: float = 1.0,
    n_paths: int = 200_000,
    prior_a: float = 0.5,
    seed: int = 20260401,
    batch_size: int = 100_000,
    max_steps: int = 10_000,
    fail_on_unfinished: bool = True,
) -> PairedDecompositionResult:
    """Evaluate deterministic vs. Gamma-mixture latency on IDENTICAL paired observation paths.

    By coupling both waiting-time modes onto the exact same simulated sequence
    (theta^(i), Y_1^(i), ..., Y_tau^(i)), query-trajectory variance cancels completely
    in the pathwise difference D^(i) = C_w * (W_gamma^(i)^rho - W_det^(i)^rho),
    yielding exact paired standard errors and 95% confidence intervals for the
    stochastic-latency Jensen penalty.
    """
    if n_paths <= 0:
        raise ValueError(f"n_paths must be positive; got {n_paths}.")
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive; got {batch_size}.")

    a_alpha, b_alpha = stopping_boundaries(alpha, prior_a=prior_a)
    delta = prior_log_odds(prior_a)
    ell_a_all, ell_b_all = llr_increments(dataset.gamma_a, dataset.gamma_b)
    ga_all = dataset.gamma_a
    gb_all = dataset.gamma_b
    cost_all = dataset.cost_cents
    mu_all = dataset.mean_latency_s

    ia, ib = policy.index_a, policy.index_b
    samplers = _build_latency_samplers(dataset, [ia, ib], "gamma_mixture")

    ss = np.random.SeedSequence(seed)
    child_obs, child_lat = ss.spawn(2)
    rng_obs = np.random.default_rng(child_obs)
    rng_lat = np.random.default_rng(child_lat)

    acc_det = _WelfordBatchAccumulator()
    acc_gam = _WelfordBatchAccumulator()
    acc_diff = _WelfordBatchAccumulator()
    sum_steps = 0.0
    total_errors = 0
    unfinished_total = 0

    remaining = n_paths
    while remaining > 0:
        m = min(batch_size, remaining)
        remaining -= m

        theta_a = rng_obs.random(m) < prior_a
        llr = np.zeros(m, dtype=np.float64)
        q_cost = np.zeros(m, dtype=np.float64)
        wait_det = np.zeros(m, dtype=np.float64)
        wait_gam = np.zeros(m, dtype=np.float64)
        steps = np.zeros(m, dtype=np.int32)

        active = np.arange(m, dtype=np.int64)
        active = active[(llr < a_alpha) & (llr > -b_alpha)]
        step = 0

        while active.size > 0 and step < max_steps:
            step += 1
            cur_llr = llr[active]
            use_a = (delta + cur_llr) >= policy.switch_threshold

            for mask_sel, j_idx in ((use_a, ia), (~use_a, ib)):
                if not np.any(mask_sel):
                    continue
                sub = active[mask_sel]
                n_sub = sub.size
                sub_theta_a = theta_a[sub]

                p_obs_a = np.where(sub_theta_a, ga_all[j_idx], 1.0 - gb_all[j_idx])
                obs_a = rng_obs.random(n_sub) < p_obs_a

                llr[sub] += np.where(obs_a, ell_a_all[j_idx], ell_b_all[j_idx])
                q_cost[sub] += cost_all[j_idx]
                wait_det[sub] += mu_all[j_idx]

                sampler = samplers[j_idx]
                assert sampler is not None
                wait_gam[sub] += sampler.sample(n_sub, rng_lat)
                steps[sub] += 1

            active = active[(llr[active] < a_alpha) & (llr[active] > -b_alpha)]

        if active.size > 0:
            unfinished_total += int(active.size)
            if fail_on_unfinished:
                raise RuntimeError(
                    f"Paired MC did not terminate for {active.size}/{m} paths within max_steps={max_steps}."
                )

        if rho == 1.0:
            wpen_det = c_w * wait_det
            wpen_gam = c_w * wait_gam
        else:
            wpen_det = c_w * np.power(wait_det, rho)
            wpen_gam = c_w * np.power(wait_gam, rho)

        tot_det = q_cost + wpen_det
        tot_gam = q_cost + wpen_gam
        diff_jensen = wpen_gam - wpen_det

        acc_det.update_batch(tot_det)
        acc_gam.update_batch(tot_gam)
        acc_diff.update_batch(diff_jensen)
        sum_steps += float(np.sum(steps))
        total_errors += int(np.sum(((delta + llr) >= 0.0) != theta_a))

    n_f = float(n_paths)
    return PairedDecompositionResult(
        mean_total_det=acc_det.mean,
        se_total_det=acc_det.standard_error,
        mean_total_gamma=acc_gam.mean,
        se_total_gamma=acc_gam.standard_error,
        mean_jensen_diff=acc_diff.mean,
        se_jensen_diff=acc_diff.standard_error,
        mean_queries=sum_steps / n_f,
        empirical_error_rate=total_errors / n_f,
        n_paths=n_paths,
        unfinished_paths=unfinished_total,
        seed=seed,
        alpha=alpha,
        c_w=c_w,
        rho=rho,
    )
