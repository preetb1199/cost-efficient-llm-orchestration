#!/usr/bin/env python3
"""Generate reproduced vector PDF/PNG figures and original-vs-reproduced comparison tables."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_orchestration.benchmark import load_dataset_json
from llm_orchestration.evaluation import load_checkpoint_keys
from llm_orchestration.visualization import plot_gap_sweep, plot_model_characteristics


def _compare_to_reference(points, ref_dict, param_attr: str):
    curves = ref_dict["curves_gap_pct"]
    x_list = ref_dict["x_alpha"]
    diffs = []
    rows = []
    for pt in points:
        pkey = f"{getattr(pt, param_attr):g}"
        if pkey not in curves:
            pkey = f"{getattr(pt, param_attr):.1f}"
        if pkey not in curves:
            continue
        idx = x_list.index(pt.x_alpha)
        ref_val = float(curves[pkey][idx])
        diff = pt.relative_gap_pct - ref_val
        diffs.append(abs(diff))
        rows.append(
            {
                param_attr: getattr(pt, param_attr),
                "x_alpha": pt.x_alpha,
                "reproduced_gap_pct": round(pt.relative_gap_pct, 4),
                "reproduced_se_pct": round(pt.relative_gap_se_pct, 4),
                "original_pdf_ref_gap_pct": ref_val,
                "diff_pct_pts": round(diff, 4),
                "abs_diff_pct_pts": round(abs(diff), 4),
            }
        )
    summary = {
        "n_compared": len(diffs),
        "mae_pct_pts": float(np.mean(diffs)) if diffs else None,
        "median_abs_diff_pct_pts": float(np.median(diffs)) if diffs else None,
        "max_abs_diff_pct_pts": float(np.max(diffs)) if diffs else None,
        "rmse_pct_pts": float(np.sqrt(np.mean(np.square(diffs)))) if diffs else None,
    }
    return summary, rows


def main() -> None:
    dataset = load_dataset_json(ROOT / "data" / "processed" / "mu_math_18_llms.json")
    ref_all = json.loads(
        (ROOT / "data" / "recovered" / "original_fig4a_fig4b_vector_reference.json").read_text(encoding="utf-8")
    )

    # 1. Figure 3: 18-LLM characteristics
    plot_model_characteristics(
        dataset,
        out_pdf=ROOT / "figures" / "reproduced" / "fig3_model_characteristics_reproduced.pdf",
        out_png=ROOT / "figures" / "reproduced" / "fig3_model_characteristics_reproduced.png",
    )

    comp_report = {}

    # 2. Figure 4a
    csv_4a = ROOT / "results" / "fig4a_varying_cw_rho1.csv"
    if csv_4a.exists():
        pts_4a = list(load_checkpoint_keys(csv_4a).values())
        ref_4a_map = {
            float(k): {x: v for x, v in zip(ref_all["fig4a"]["x_alpha"], vals)}
            for k, vals in ref_all["fig4a"]["curves_gap_pct"].items()
        }
        plot_gap_sweep(
            pts_4a,
            group_by="c_w",
            title=r"Reproduced Fig. 4(a): Relative Gap vs. Reliability ($\rho = 1$, Varying $C_w$)",
            out_pdf=ROOT / "figures" / "reproduced" / "fig4a_gap_varying_cw_reproduced.pdf",
            out_png=ROOT / "figures" / "reproduced" / "fig4a_gap_varying_cw_reproduced.png",
            reference_curves=ref_4a_map,
        )
        s4a, r4a = _compare_to_reference(pts_4a, ref_all["fig4a"], "c_w")
        comp_report["fig4a_comparison"] = s4a
        with (ROOT / "results" / "comparison_fig4a_original_vs_reproduced.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(r4a[0].keys()))
            w.writeheader()
            w.writerows(sorted(r4a, key=lambda d: (d["c_w"], d["x_alpha"])))
        print("Fig 4a comparison summary:", json.dumps(s4a, indent=2))

    # 3. Figure 4b
    csv_4b = ROOT / "results" / "fig4b_varying_rho_cw001.csv"
    if csv_4b.exists():
        pts_4b = list(load_checkpoint_keys(csv_4b).values())
        ref_4b_map = {
            float(k): {x: v for x, v in zip(ref_all["fig4b"]["x_alpha"], vals)}
            for k, vals in ref_all["fig4b"]["curves_gap_pct"].items()
        }
        plot_gap_sweep(
            pts_4b,
            group_by="rho",
            title=r"Reproduced Fig. 4(b): Relative Gap vs. Reliability ($C_w = 0.01$, Varying $\rho$)",
            out_pdf=ROOT / "figures" / "reproduced" / "fig4b_gap_varying_rho_reproduced.pdf",
            out_png=ROOT / "figures" / "reproduced" / "fig4b_gap_varying_rho_reproduced.png",
            reference_curves=ref_4b_map,
        )
        s4b, r4b = _compare_to_reference(pts_4b, ref_all["fig4b"], "rho")
        comp_report["fig4b_comparison"] = s4b
        with (ROOT / "results" / "comparison_fig4b_original_vs_reproduced.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(r4b[0].keys()))
            w.writeheader()
            w.writerows(sorted(r4b, key=lambda d: (d["rho"], d["x_alpha"])))
        print("Fig 4b comparison summary:", json.dumps(s4b, indent=2))

    (ROOT / "results" / "original_vs_reproduced_summary.json").write_text(
        json.dumps(comp_report, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
