"""Experiment orchestration, gap metrics, checkpointing, and manifest logging."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
import datetime as dt
import json
from pathlib import Path
from typing import Dict, Iterable, List, Literal, Optional, Sequence
import numpy as np

from .bellman_linear import solve_linear_bellman
from .bellman_nonlinear import solve_nonlinear_bellman
from .model_statistics import ModelDataset
from .monte_carlo import simulate_policy_monte_carlo
from .sequential_policy import TwoLLMPolicy
from .specialist_selection import select_specialists


@dataclass(frozen=True)
class EvaluationPoint:
    """Single (c_w, rho, x_alpha) comparison between Policy 2LLM and Bellman benchmark."""

    x_alpha: int
    alpha: float
    c_w: float
    rho: float
    specialist_a: str
    specialist_b: str
    asymptotic_lb: float
    mc_total_cost: float
    mc_se_total_cost: float
    mc_query_cost: float
    mc_waiting_penalty: float
    mc_mean_waiting_s: float
    mc_mean_queries: float
    mc_empirical_error: float
    mc_n_paths: int
    mc_unfinished_paths: int
    bellman_cost: float
    relative_gap_pct: float
    relative_gap_se_pct: float
    bellman_solver: str
    latency_mode: str
    seed: int


def relative_gap_percent(policy_cost: float, benchmark_cost: float) -> float:
    """Compute 100 * (policy_cost - benchmark_cost) / benchmark_cost."""
    if benchmark_cost <= 0.0:
        raise ValueError(f"benchmark_cost must be positive; got {benchmark_cost}.")
    return 100.0 * (policy_cost - benchmark_cost) / benchmark_cost


def evaluate_point(
    dataset: ModelDataset,
    x_alpha: int,
    c_w: float,
    rho: float = 1.0,
    n_paths: int = 200_000,
    seed: int = 20260401,
    latency_mode: Literal["gamma_mixture", "deterministic"] = "gamma_mixture",
    solver_mode: Literal["auto", "linear_1d", "nonlinear_2d"] = "auto",
    linear_delta_l: float = 0.0025,
    nonlinear_num_l: int = 4001,
    nonlinear_delta_w: float = 0.125,
    nonlinear_w_max: float = 500.0,
    prior_a: float = 0.5,
) -> EvaluationPoint:
    """Evaluate Policy 2LLM against the corresponding Bellman benchmark at one point."""
    alpha = 10.0 ** (-x_alpha)
    sel = select_specialists(dataset, alpha=alpha, c_w=c_w, rho=rho, prior_a=prior_a, c0=0.0)
    policy = TwoLLMPolicy(
        index_a=sel.index_a,
        index_b=sel.index_b,
        name_a=sel.name_a,
        name_b=sel.name_b,
    )

    mc = simulate_policy_monte_carlo(
        dataset=dataset,
        policy=policy,
        alpha=alpha,
        c_w=c_w,
        rho=rho,
        n_paths=n_paths,
        prior_a=prior_a,
        latency_mode=latency_mode,
        seed=seed,
    )

    use_linear = (solver_mode == "linear_1d") or (solver_mode == "auto" and rho == 1.0)
    if use_linear:
        bell = solve_linear_bellman(
            dataset=dataset,
            alpha=alpha,
            c_w=c_w,
            prior_a=prior_a,
            delta_l=linear_delta_l,
        )
        bell_cost = bell.value_at_zero
        solver_tag = f"linear_1d(dL={linear_delta_l})"
    else:
        bell_nl = solve_nonlinear_bellman(
            dataset=dataset,
            alpha=alpha,
            c_w=c_w,
            rho=rho,
            prior_a=prior_a,
            num_l=nonlinear_num_l,
            delta_w=nonlinear_delta_w,
            w_max=nonlinear_w_max,
        )
        bell_cost = bell_nl.value_at_zero
        solver_tag = f"nonlinear_2d(NL={nonlinear_num_l},dw={nonlinear_delta_w},Wmax={nonlinear_w_max},{bell_nl.backend_used})"

    gap_pct = relative_gap_percent(mc.mean_total_cost, bell_cost)
    gap_se_pct = 100.0 * mc.se_total_cost / bell_cost

    return EvaluationPoint(
        x_alpha=x_alpha,
        alpha=alpha,
        c_w=c_w,
        rho=rho,
        specialist_a=sel.name_a,
        specialist_b=sel.name_b,
        asymptotic_lb=sel.lower_bound_total,
        mc_total_cost=mc.mean_total_cost,
        mc_se_total_cost=mc.se_total_cost,
        mc_query_cost=mc.mean_query_cost,
        mc_waiting_penalty=mc.mean_waiting_penalty,
        mc_mean_waiting_s=mc.mean_waiting_time_s,
        mc_mean_queries=mc.mean_queries,
        mc_empirical_error=mc.empirical_error_rate,
        mc_n_paths=mc.n_paths,
        mc_unfinished_paths=mc.unfinished_paths,
        bellman_cost=bell_cost,
        relative_gap_pct=gap_pct,
        relative_gap_se_pct=gap_se_pct,
        bellman_solver=solver_tag,
        latency_mode=latency_mode,
        seed=seed,
    )


def save_evaluation_csv(points: Sequence[EvaluationPoint], out_path: str | Path) -> Path:
    """Write a sequence of EvaluationPoint records to CSV."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not points:
        raise ValueError("Cannot write empty evaluation results.")
    fieldnames = list(asdict(points[0]).keys())
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for pt in points:
            writer.writerow(asdict(pt))
    return out_path


def load_checkpoint_keys(csv_path: Path) -> Dict[tuple, EvaluationPoint]:
    """Load previously completed (c_w, rho, x_alpha) records from a checkpoint CSV."""
    if not csv_path.exists():
        return {}
    existing: Dict[tuple, EvaluationPoint] = {}
    with csv_path.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            pt = EvaluationPoint(
                x_alpha=int(row["x_alpha"]),
                alpha=float(row["alpha"]),
                c_w=float(row["c_w"]),
                rho=float(row["rho"]),
                specialist_a=row["specialist_a"],
                specialist_b=row["specialist_b"],
                asymptotic_lb=float(row["asymptotic_lb"]),
                mc_total_cost=float(row["mc_total_cost"]),
                mc_se_total_cost=float(row["mc_se_total_cost"]),
                mc_query_cost=float(row["mc_query_cost"]),
                mc_waiting_penalty=float(row["mc_waiting_penalty"]),
                mc_mean_waiting_s=float(row["mc_mean_waiting_s"]),
                mc_mean_queries=float(row["mc_mean_queries"]),
                mc_empirical_error=float(row["mc_empirical_error"]),
                mc_n_paths=int(row["mc_n_paths"]),
                mc_unfinished_paths=int(row["mc_unfinished_paths"]),
                bellman_cost=float(row["bellman_cost"]),
                relative_gap_pct=float(row["relative_gap_pct"]),
                relative_gap_se_pct=float(row["relative_gap_se_pct"]),
                bellman_solver=row["bellman_solver"],
                latency_mode=row["latency_mode"],
                seed=int(row["seed"]),
            )
            key = (round(pt.c_w, 8), round(pt.rho, 8), pt.x_alpha)
            existing[key] = pt
    return existing


def write_experiment_manifest(
    manifest_path: str | Path,
    experiment_name: str,
    config: dict,
    dataset: ModelDataset,
    outputs: List[str],
    extra: Optional[dict] = None,
) -> Path:
    """Write a structured JSON reproducibility manifest for an experiment run."""
    manifest_path = Path(manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "experiment_name": experiment_name,
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "dataset": {
            "name": dataset.name,
            "provenance": dataset.provenance,
            "num_models": len(dataset),
        },
        "config": config,
        "outputs": outputs,
    }
    if extra:
        payload["diagnostics"] = extra
    manifest_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return manifest_path
