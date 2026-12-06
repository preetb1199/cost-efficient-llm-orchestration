"""Publication-quality vector PDF & high-DPI PNG figure generators."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable

from .evaluation import EvaluationPoint
from .model_statistics import ModelDataset

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "STIXGeneral"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def plot_model_characteristics(
    dataset: ModelDataset,
    out_pdf: str | Path,
    out_png: Optional[str | Path] = None,
) -> None:
    """Reproduce Figure 3: 18-LLM TPR vs. TNR bubble chart colored by cost and sized by speed."""
    fig, ax = plt.subplots(figsize=(8.6, 5.8), facecolor="white")

    tpr = dataset.gamma_a * 100.0
    tnr = dataset.gamma_b * 100.0
    cost = dataset.cost_cents
    lat = dataset.mean_latency_s
    # Bubble area scales inversely with latency (faster models = larger bubbles)
    sizes = 420.0 / np.power(lat, 0.72)

    norm = Normalize(vmin=float(np.min(cost)), vmax=float(np.max(cost)))
    cmap = plt.get_cmap("viridis_r")
    sc = ax.scatter(
        tnr,
        tpr,
        s=sizes * 3.0,
        c=cost,
        cmap=cmap,
        norm=norm,
        alpha=0.88,
        edgecolors="#1A202C",
        linewidths=0.9,
        zorder=5,
    )

    # Custom label offsets to minimize collisions across the 18 models
    offsets: Dict[str, tuple[float, float]] = {
        "Gemini 3 Flash Preview": (-1.5, -1.6),
        "GLM 5.1": (-2.4, -1.4),
        "GPT-4.1 Mini": (-3.0, 1.0),
        "Kimi K2 0905": (-4.5, 0.9),
        "DeepSeek V3.2": (-5.0, -1.3),
        "DeepSeek V3": (0.8, 0.7),
        "Mistral Medium 3.1": (0.8, -1.2),
        "Grok 4.3": (0.9, 0.8),
        "Llama 4 Maverick": (-5.2, -1.5),
        "Gemini 2.5 Flash": (-1.2, -1.8),
        "Qwen3-235B-A22B-2507": (-5.8, -1.5),
        "Mistral Large 2512": (-5.5, 0.8),
        "Qwen2.5-72B-Instruct": (-5.0, 1.0),
        "Mistral Small 3.2 24B": (-5.2, -1.6),
        "Llama 3.3 70B Instruct": (-4.8, -1.4),
        "Qwen2.5-7B-Instruct": (0.9, 0.7),
        "Llama 3.1 70B Instruct": (0.9, -1.2),
        "Claude 3.5 Haiku": (-4.5, -1.6),
    }

    for i, m in enumerate(dataset.models):
        dx, dy = offsets.get(m.name, (0.6, 0.6))
        ax.annotate(
            m.name,
            xy=(tnr[i], tpr[i]),
            xytext=(tnr[i] + dx, tpr[i] + dy),
            fontsize=7.0,
            color="#1A202C",
            fontweight="bold" if m.name in ("Gemini 3 Flash Preview", "Gemini 2.5 Flash", "Mistral Small 3.2 24B") else "normal",
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.55) if abs(dx) > 1.2 or abs(dy) > 1.2 else None,
            zorder=7,
        )

    ax.plot([60, 92], [60, 92], color="#94A3B8", ls="--", lw=0.9, zorder=2, label="Symmetric accuracy (TPR = TNR)")
    cbar = fig.colorbar(sc, ax=ax, pad=0.02)
    cbar.set_label("Average cost per query [cents]", fontsize=9.0)
    cbar.ax.tick_params(labelsize=8.0)

    ax.set_xlim(60.0, 92.5)
    ax.set_ylim(59.5, 93.5)
    ax.set_xlabel(r"True Negative Rate $\gamma_{j,B}$ (TNR) [%]", fontsize=9.5)
    ax.set_ylabel(r"True Positive Rate $\gamma_{j,A}$ (TPR) [%]", fontsize=9.5)
    ax.set_title(
        r"Recovered 18-LLM $\mu$-MATH Characteristics (Size $\propto$ Speed, Color = Cost)",
        fontsize=10.5,
        fontweight="bold",
        color="#1B365D",
        pad=8,
    )
    ax.grid(True, ls=":", alpha=0.45)
    ax.legend(loc="lower left", fontsize=8.0, framealpha=0.95)
    ax.tick_params(labelsize=8.2)

    out_pdf = Path(out_pdf)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.08)
    if out_png is not None:
        out_png = Path(out_png)
        out_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_png, dpi=220, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def plot_gap_sweep(
    points: Sequence[EvaluationPoint],
    group_by: str,
    title: str,
    out_pdf: str | Path,
    out_png: Optional[str | Path] = None,
    reference_curves: Optional[Dict[float, Dict[int, float]]] = None,
) -> None:
    """Plot relative performance gap (%) vs. x = log10(1/alpha) across parameter sweeps.

    Args:
        points: Sequence of EvaluationPoint outputs.
        group_by: Either "c_w" (for Fig 4a) or "rho" (for Fig 4b).
        title: Figure title.
        out_pdf: Destination vector PDF path.
        out_png: Optional high-DPI PNG path.
        reference_curves: Optional mapping `param_val -> {x_alpha: ref_gap_pct}` from
            the original manuscript figures for direct overlay comparison.
    """
    grouped: Dict[float, List[EvaluationPoint]] = {}
    for pt in points:
        key = pt.c_w if group_by == "c_w" else pt.rho
        grouped.setdefault(key, []).append(pt)

    keys = sorted(grouped.keys())
    cmap = plt.get_cmap("viridis" if group_by == "c_w" else "plasma")
    colors = [cmap(i / max(len(keys) - 1, 1)) for i in range(len(keys))]

    fig, ax = plt.subplots(figsize=(8.0, 5.2), facecolor="white")
    for k, col in zip(keys, colors):
        pts = sorted(grouped[k], key=lambda p: p.x_alpha)
        xs = np.array([p.x_alpha for p in pts], dtype=np.float64)
        ys = np.array([p.relative_gap_pct for p in pts], dtype=np.float64)
        yerr = np.array([1.96 * p.relative_gap_se_pct for p in pts], dtype=np.float64)
        lbl = rf"$C_w = {k:g}$" if group_by == "c_w" else rf"$\rho = {k:g}$"
        ax.errorbar(
            xs,
            ys,
            yerr=yerr,
            color=col,
            marker="o",
            ms=4.2,
            lw=1.7,
            capsize=2.0,
            label=lbl,
            zorder=5,
        )
        if reference_curves and k in reference_curves:
            ref_map = reference_curves[k]
            rxs = sorted(ref_map.keys())
            rys = [ref_map[rx] for rx in rxs]
            ax.plot(rxs, rys, color=col, ls=":", lw=1.1, alpha=0.65, zorder=3)

    ax.axhline(0.0, color="#94A3B8", lw=0.8, ls="--")
    ax.set_xlim(0.7, 10.3)
    ax.set_xticks(range(1, 11))
    ax.set_xlabel(r"Reliability exponent $x = \log_{10}(1/\alpha)$", fontsize=9.5)
    ax.set_ylabel("Relative gap to deterministic Bellman benchmark [%]", fontsize=9.5)
    ax.set_title(title, fontsize=10.2, fontweight="bold", color="#1B365D", pad=8)
    ax.grid(True, ls=":", alpha=0.45)
    ax.legend(
        loc="upper right",
        fontsize=7.6,
        ncol=2 if len(keys) > 6 else 1,
        framealpha=0.95,
    )
    ax.tick_params(labelsize=8.4)

    out_pdf = Path(out_pdf)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.08)
    if out_png is not None:
        out_png = Path(out_png)
        out_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_png, dpi=220, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
