#!/usr/bin/env python3
"""Run Experiment 2 (Figure 4b): C_w = 0.01 with varying rho in [1, 2] and x in 1..10.

Uses the 2D augmented-state nonlinear Bellman solver (N_L=4001, dw=0.125s, W_max=500s)
and 1,000,000 Monte Carlo paths per setting (configurable), with full checkpointing.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_orchestration.benchmark import load_dataset_json
from llm_orchestration.evaluation import (
    evaluate_point,
    load_checkpoint_keys,
    save_evaluation_csv,
    write_experiment_manifest,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Figure 4b varying-rho experiment (C_w = 0.01).")
    parser.add_argument("--config", type=str, default=str(ROOT / "configs" / "fig4b_varying_rho.yaml"))
    parser.add_argument("--n-paths", type=int, default=None, help="Optional override for MC path count.")
    parser.add_argument("--no-resume", action="store_true", help="Recompute all points from scratch.")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.n_paths is not None:
        cfg["n_paths"] = args.n_paths

    dataset = load_dataset_json(ROOT / cfg["dataset_json"])
    out_csv = ROOT / cfg["output_csv"]
    manifest_json = ROOT / cfg["manifest_json"]

    completed = {} if args.no_resume else load_checkpoint_keys(out_csv)
    rho_vals = [float(v) for v in cfg["rho_values"]]
    x_vals = [int(v) for v in cfg["x_alpha_values"]]
    c_w = float(cfg["c_w"])
    n_paths = int(cfg["n_paths"])
    base_seed = int(cfg["base_seed"])

    t0 = time.perf_counter()
    total = len(rho_vals) * len(x_vals)
    done_idx = 0

    for i_r, rho in enumerate(rho_vals):
        for i_x, x_alpha in enumerate(x_vals):
            done_idx += 1
            key = (round(c_w, 8), round(rho, 8), x_alpha)
            if key in completed:
                continue
            seed = base_seed + i_r * 1000 + x_alpha
            pt = evaluate_point(
                dataset=dataset,
                x_alpha=x_alpha,
                c_w=c_w,
                rho=rho,
                n_paths=n_paths,
                seed=seed,
                latency_mode=cfg["latency_mode"],
                solver_mode=cfg["solver_mode"],
                nonlinear_num_l=int(cfg["nonlinear_num_l"]),
                nonlinear_delta_w=float(cfg["nonlinear_delta_w"]),
                nonlinear_w_max=float(cfg["nonlinear_w_max"]),
                prior_a=float(cfg["prior_a"]),
            )
            completed[key] = pt
            ordered = [
                completed[(round(c_w, 8), round(rv, 8), xv)]
                for rv in rho_vals
                for xv in x_vals
                if (round(c_w, 8), round(rv, 8), xv) in completed
            ]
            save_evaluation_csv(ordered, out_csv)
            elapsed = time.perf_counter() - t0
            print(
                f"[{done_idx:2d}/{total}] rho={rho:<3g} x={x_alpha:2d} "
                f"MC={pt.mc_total_cost:8.4f}±{pt.mc_se_total_cost:.4f} "
                f"Bell={pt.bellman_cost:8.4f} gap={pt.relative_gap_pct:6.2f}% "
                f"({elapsed:5.1f}s)",
                flush=True,
            )

    ordered_all = [
        completed[(round(c_w, 8), round(rv, 8), xv)]
        for rv in rho_vals
        for xv in x_vals
    ]
    save_evaluation_csv(ordered_all, out_csv)
    elapsed_total = time.perf_counter() - t0
    write_experiment_manifest(
        manifest_path=manifest_json,
        experiment_name=cfg["experiment_name"],
        config=cfg,
        dataset=dataset,
        outputs=[cfg["output_csv"]],
        extra={"wall_clock_seconds": round(elapsed_total, 2), "num_points": len(ordered_all)},
    )
    print(f"Completed {len(ordered_all)} points in {elapsed_total:.1f}s -> {out_csv}")


if __name__ == "__main__":
    main()
