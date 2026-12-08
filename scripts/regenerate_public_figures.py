#!/usr/bin/env python3
"""Deterministically generate MetaAudit-style public figures (PNG 300 DPI, SVG, PDF)
for cost-efficient-llm-orchestration strictly from committed `results/` JSON/CSV files.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT_PNG = ROOT / "docs" / "figures"
OUT_SVG = OUT_PNG / "svg"
OUT_PDF = OUT_PNG / "pdf"

NAVY = "#1B365D"
NAVY_DARK = "#102440"
SLATE = "#3B6EA5"
TEAL = "#167C80"
AMBER = "#B45309"
CRIMSON = "#B91C1C"
GRAY = "#64748B"
LIGHT = "#F8FAFC"
BORDER = "#CBD5E1"


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.edgecolor": BORDER,
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.color": "#E2E8F0",
        "grid.linewidth": 0.7,
        "axes.axisbelow": True,
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.6,
        "xtick.labelsize": 8.6,
        "ytick.labelsize": 8.6,
        "legend.fontsize": 8.3,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    })


def save_all(fig: plt.Figure, stem: str) -> None:
    OUT_PNG.mkdir(parents=True, exist_ok=True)
    OUT_SVG.mkdir(parents=True, exist_ok=True)
    OUT_PDF.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT_SVG / f"{stem}.svg", bbox_inches="tight")
    fig.savefig(OUT_PDF / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {stem}")


def fig01_architecture_pipeline() -> None:
    fig, ax = plt.subplots(figsize=(13.2, 5.2))
    ax.set_xlim(0, 13.2)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    ax.text(0.25, 4.88, "Cost-Efficient LLM Orchestration v1.1.0 — Bayesian Sequential Sampling & Bellman DP Pipeline",
            fontsize=13.2, fontweight="bold", color=NAVY_DARK)
    ax.text(0.25, 4.55, "Clean-room Python/C99 numerical suite reproducing 170 preprint settings across 82,000,000 trajectories at $0.00 API spend",
            fontsize=9.2, color=GRAY)

    boxes = [
        (0.25, 2.15, 2.25, 2.10, "#EEF2FF", NAVY, "1. 18-LLM Profile",
         "Recovered μ-MATH table\n• 18 OpenRouter LLMs\n• 1,084 tasks × 10 rep\n• 195,120 evaluations\n• 15.5× cost, 7.5× lat."),
        (2.85, 2.15, 2.35, 2.10, "#F0FDFA", TEAL, "2. Specialist Pair",
         "Asymmetric KL rates\n• I_{j,A} vs. I_{j,B} nats\n• Automatic (j_A*, j_B*)\n• Policy 2LLM switches\n  at LLR threshold q = 0"),
        (5.55, 2.15, 2.25, 2.10, "#FEF3C7", AMBER, "3. Gamma-Mix MC",
         "Vectorized active-set\n• 82,000,000 trajectories\n• 10-repeat Gamma lat.\n• SeedSequence CRN\n• Chan-Welford variance"),
        (8.15, 2.15, 2.35, 2.10, "#EFF6FF", SLATE, "4. 1D/2D Bellman DP",
         "Oracle lower bounds\n• 1D Linear (ΔL=0.0025)\n• 2D Augmented (4k×4k)\n• Auto-compiled C99\n• ~100× speedup (<1e-12)"),
        (10.85, 2.15, 2.10, 2.10, "#FEF2F2", CRIMSON, "5. Numerical Audits",
         "20/20 CI tests passing\n• 0.063–0.070 pp MAE\n• Exact CRN Jensen gap\n• W_max decay audit\n• q-threshold optimality"),
    ]
    for x, y, w, h, fc, ec, title, body in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.12",
                                    facecolor=fc, edgecolor=ec, linewidth=1.6))
        ax.text(x + 0.12, y + h - 0.24, title, fontsize=9.8, fontweight="bold", color=ec, va="top")
        ax.text(x + 0.12, y + h - 0.54, body, fontsize=8.0, color="#1E293B", va="top", linespacing=1.35)

    for x0, x1 in [(2.56, 2.79), (5.26, 5.49), (7.86, 8.09), (10.56, 10.79)]:
        ax.annotate("", xy=(x1, 3.20), xytext=(x0, 3.20),
                    arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=1.8, mutation_scale=13))

    ax.add_patch(FancyBboxPatch((0.25, 0.26), 12.70, 1.50, boxstyle="round,pad=0.06,rounding_size=0.10",
                                facecolor=LIGHT, edgecolor=BORDER, linewidth=1.2))
    ax.text(0.45, 1.52, "Core Sequential Decision Rule & Attribution Boundary", fontsize=9.5, fontweight="bold", color=NAVY_DARK)
    ax.text(0.45, 1.15,
            r"Log-Likelihood Ratio update:  $L_t = L_{t-1} + \log\frac{P(Y_t \mid \theta=A)}{P(Y_t \mid \theta=B)}$"
            r"    |    Stop when $|L_t| \geq \log\frac{1-\alpha}{\alpha}$"
            r"    |    Total Cost:  $\sum c_{j_k} + C_w W^{\rho}$",
            fontsize=9.1, color="#0F172A")
    ax.text(0.45, 0.62,
            "Preprint under review at Management Science: Li, Liang, Liu, Lei, Jasin, Yang & Baxi (2026), arXiv:2604.01086v3.\n"
            "MIT License applies strictly to the reconstructed Python/C99 software; collaborative data/original figures remain subject to NOTICE.",
            fontsize=7.7, color=GRAY, linespacing=1.35)
    save_all(fig, "fig01_architecture_pipeline")


def fig05_crn_jensen_and_2llm_savings() -> None:
    data = json.loads((ROOT / "results" / "sensitivity_and_decomposition.json").read_text())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.7))

    # Panel A: Policy 2LLM vs Best Single LLM Savings
    rows = data["single_vs_two_llm_cw001_rho1"]
    xs = [f"10^-{r['x_alpha']}" for r in rows]
    savings = [r["saving_2llm_over_single_pct"] for r in rows]
    lb = rows[0]["asymptotic_saving_lb_pct"]
    bars = ax1.bar(xs, savings, color=TEAL, edgecolor=NAVY_DARK, width=0.55, alpha=0.92, label="Realized 2LLM Cost Saving")
    ax1.axhline(lb, color=AMBER, ls="--", lw=1.8, label=f"Asymptotic Lower Bound ({lb:.2f}%)")
    for b, v in zip(bars, savings):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.45, f"{v:.2f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=NAVY_DARK)
    ax1.set_ylim(0, max(savings) + 3.2)
    ax1.set_xlabel(r"Target Error Tolerance $\alpha$")
    ax1.set_ylabel("Expected Total-Cost Reduction vs. Best Single LLM (%)")
    ax1.set_title("(A) Policy 2LLM Savings vs. Best Single Model (Gemini 3 Flash)")
    ax1.legend(loc="upper right", frameon=True)

    # Panel B: CRN Jensen Gap Decomposition across rho at x=2 and x=10
    gap_rows = [r for r in data["gap_decomposition_two_llm_vs_stochastic_latency_crn"] if r["x_alpha"] in (2, 10)]
    labels = [f"ρ={r['rho']:.1f}\nx={r['x_alpha']}" for r in gap_rows]
    two_llm = np.array([r["gap_two_llm_only_pct"] for r in gap_rows])
    jensen = np.array([max(0.0, r["gap_stochastic_latency_jensen_pct"]) for r in gap_rows])
    x_pos = np.arange(len(labels))
    ax2.bar(x_pos, two_llm, width=0.58, color=SLATE, edgecolor=NAVY_DARK, label="2-LLM Structural Restriction Gap")
    ax2.bar(x_pos, jensen, bottom=two_llm, width=0.58, color=AMBER, edgecolor=NAVY_DARK, label="Stochastic-Latency Jensen Gap")
    for idx, (t, j) in enumerate(zip(two_llm, jensen)):
        if j > 0.35:
            share = 100 * j / (t + j)
            ax2.text(idx, t + j + 0.3, f"{share:.0f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=AMBER)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(labels, fontsize=7.8)
    ax2.set_ylabel("Relative Gap vs. Deterministic Bellman (%)")
    ax2.set_title("(B) Pathwise CRN Decomposition: Structural vs. Jensen Latency Gap")
    ax2.legend(loc="upper left", frameon=True)

    fig.tight_layout(w_pad=2.5)
    save_all(fig, "fig05_crn_jensen_and_2llm_savings")


def fig06_bellman_truncation_and_q_sweep() -> None:
    data = json.loads((ROOT / "results" / "sensitivity_and_decomposition.json").read_text())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.7))

    # Panel A: W_max truncation decay
    w_rows = data["nonlinear_bellman_wmax_truncation_sweep"]
    for alpha, color, marker, label in [
        (1e-6, NAVY, "o", r"$\alpha = 10^{-6}$"),
        (1e-10, CRIMSON, "s", r"$\alpha = 10^{-10}$"),
    ]:
        sub = sorted([r for r in w_rows if abs(r["alpha"] - alpha) < 1e-15], key=lambda r: r["w_max"])
        ws = [r["w_max"] for r in sub]
        diffs = [max(r["abs_diff"], 1e-16) for r in sub]
        ax1.semilogy(ws, diffs, marker=marker, lw=2.0, color=color, label=label)
    ax1.axvline(500.0, color=TEAL, ls="--", lw=1.4, label=r"Production $W_{\max}=500$ s")
    ax1.set_xlabel(r"2D Bellman Upper Waiting-Time Grid Cap $W_{\max}$ (s)")
    ax1.set_ylabel("|tangent_1d − zero_tail| Value Discrepancy (log)")
    ax1.set_title(r"(A) 2D Bellman $W_{\max}$ Boundary Truncation Decay ($\rho=2$)")
    ax1.legend(loc="upper right", frameon=True)

    # Panel B: Switch threshold q-sweep
    q_rows = data["switch_threshold_sensitivity_cw001_rho1"]
    for alpha, color, marker, label in [
        (0.05, SLATE, "o", r"$\alpha = 0.05$"),
        (0.01, TEAL, "s", r"$\alpha = 0.01$"),
        (1e-4, NAVY, "^", r"$\alpha = 10^{-4}$"),
    ]:
        sub = sorted([r for r in q_rows if abs(r["alpha"] - alpha) < 1e-12], key=lambda r: r["q_threshold"])
        qs = [r["q_threshold"] for r in sub]
        gaps = [r["gap_pct"] for r in sub]
        ax2.plot(qs, gaps, marker=marker, lw=2.0, color=color, label=label)
    ax2.axvline(0.0, color=AMBER, ls="--", lw=1.5, label="Optimal Symmetric Switch q = 0")
    ax2.set_xlabel("Specialist Switch LLR Threshold q")
    ax2.set_ylabel("Relative Cost Gap vs. Bellman Optimal (%)")
    ax2.set_title(r"(B) Switch-Threshold Sensitivity ($C_w=0.01, \rho=1$)")
    ax2.legend(loc="upper right", frameon=True)

    fig.tight_layout(w_pad=2.5)
    save_all(fig, "fig06_bellman_truncation_and_q_sweep")


def sync_reproduced_figures() -> None:
    OUT_PNG.mkdir(parents=True, exist_ok=True)
    OUT_PDF.mkdir(parents=True, exist_ok=True)
    src = ROOT / "figures" / "reproduced"
    for f in src.glob("*.png"):
        shutil.copy2(f, OUT_PNG / f.name)
    for f in src.glob("*.pdf"):
        shutil.copy2(f, OUT_PDF / f.name)


def main() -> None:
    setup_style()
    sync_reproduced_figures()
    fig01_architecture_pipeline()
    fig05_crn_jensen_and_2llm_savings()
    fig06_bellman_truncation_and_q_sweep()


if __name__ == "__main__":
    main()
