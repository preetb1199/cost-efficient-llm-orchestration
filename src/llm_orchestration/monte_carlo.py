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

    # Exact running accumulators over all paths
    sum_tot = 0.0
    sum_tot2 = 0.0
    sum_qcost = 0.0
    sum_qcost2 = 0.0
    sum_wpen = 0.0
    sum_wpen2 = 0.0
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

        active = np.arange(m, dtype=np.int64)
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

        # Terminal decision: A if L >= A_alpha (or >= 0 if unfinished diagnostic)
        dec_a = llr >= 0.0
        errors = dec_a != theta_a

        sum_tot += float(np.sum(tot_cost))
        sum_tot2 += float(np.sum(tot_cost * tot_cost))
        sum_qcost += float(np.sum(q_cost))
        sum_qcost2 += float(np.sum(q_cost * q_cost))
        sum_wpen += float(np.sum(w_pen))
        sum_wpen2 += float(np.sum(w_pen * w_pen))
        sum_wait += float(np.sum(wait_t))
        sum_steps += float(np.sum(steps))
        total_errors += int(np.sum(errors))

    n_f = float(n_paths)
    mean_tot = sum_tot / n_f
    var_tot = max((sum_tot2 - n_f * mean_tot * mean_tot) / max(n_paths - 1, 1), 0.0)
    se_tot = float(np.sqrt(var_tot / n_f))

    mean_qc = sum_qcost / n_f
    var_qc = max((sum_qcost2 - n_f * mean_qc * mean_qc) / max(n_paths - 1, 1), 0.0)
    se_qc = float(np.sqrt(var_qc / n_f))

    mean_wp = sum_wpen / n_f
    var_wp = max((sum_wpen2 - n_f * mean_wp * mean_wp) / max(n_paths - 1, 1), 0.0)
    se_wp = float(np.sqrt(var_wp / n_f))

    return MonteCarloResult(
        mean_total_cost=mean_tot,
        se_total_cost=se_tot,
        mean_query_cost=mean_qc,
        se_query_cost=se_qc,
        mean_waiting_penalty=mean_wp,
        se_waiting_penalty=se_wp,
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
