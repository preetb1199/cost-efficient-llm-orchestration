#!/usr/bin/env python3
"""Prepare processed JSON/CSV datasets from recovered artifacts and build example data."""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_orchestration.benchmark import (
    export_summary_csv,
    load_mu_math_xlsx,
    save_dataset_json,
)
from llm_orchestration.model_statistics import build_example_two_specialist_dataset


# Exact values decoded from the original vector PDF figure streams:
#   figures/original/Figure4a_final_paper_PB.pdf
#   figures/original/Figure4b_final_paper_PB.pdf
# Explicitly labeled as vector-PDF-extracted reference estimates, not original raw CSV logs.
ORIGINAL_FIG4A_VECTOR_REF = {
    "source_file": "figures/original/Figure4a_final_paper_PB.pdf",
    "provenance": "digitized_from_original_vector_pdf",
    "rho": 1.0,
    "x_alpha": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    "curves_gap_pct": {
        "0.001": [3.07, 1.26, 1.16, 1.27, 0.88, 0.72, 0.40, 0.58, 0.34, 0.47],
        "0.005": [11.68, 2.85, 2.00, 2.45, 1.91, 1.40, 0.85, 1.01, 0.83, 0.88],
        "0.01":  [33.63, 10.80, 6.63, 5.27, 4.78, 2.91, 2.59, 2.66, 2.44, 2.25],
        "0.02":  [20.31, 4.63, 3.91, 4.15, 3.32, 1.68, 1.69, 2.07, 1.87, 1.70],
        "0.03":  [15.48, 2.75, 3.72, 4.16, 3.38, 1.88, 1.88, 2.30, 2.12, 1.88],
        "0.05":  [32.08, 4.95, 5.19, 5.17, 5.63, 4.04, 2.13, 2.24, 2.88, 2.69],
        "0.08":  [29.54, 5.01, 5.14, 5.03, 5.12, 3.59, 1.96, 2.05, 2.67, 2.37],
        "0.1":   [28.47, 5.04, 5.19, 4.99, 4.92, 3.49, 1.95, 2.00, 2.59, 2.28],
        "0.5":   [24.02, 5.56, 5.57, 4.82, 4.26, 3.27, 1.99, 1.77, 2.29, 2.02],
        "1.0":   [23.66, 5.78, 5.64, 4.82, 4.23, 3.24, 2.01, 1.74, 2.25, 1.98],
        "1.2":   [23.60, 5.81, 5.66, 4.82, 4.22, 3.25, 2.01, 1.74, 2.25, 1.98],
    },
}

ORIGINAL_FIG4B_VECTOR_REF = {
    "source_file": "figures/original/Figure4b_final_paper_PB.pdf",
    "provenance": "digitized_from_original_vector_pdf",
    "c_w": 0.01,
    "x_alpha": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    "curves_gap_pct": {
        "1.0": [33.68, 10.93, 6.75, 5.32, 5.07, 2.84, 2.63, 2.71, 2.41, 2.26],
        "1.2": [22.85, 5.34, 4.50, 4.64, 4.01, 2.12, 2.18, 2.67, 2.29, 2.17],
        "1.4": [20.23, 6.11, 6.62, 6.51, 6.51, 4.72, 2.67, 2.71, 3.54, 3.00],
        "1.6": [42.49, 7.66, 8.11, 7.82, 6.95, 5.40, 3.41, 3.23, 4.05, 3.40],
        "1.8": [46.40, 9.77, 10.19, 9.60, 7.91, 6.52, 4.38, 4.01, 4.83, 4.04],
        "2.0": [52.15, 12.21, 12.55, 11.63, 9.28, 7.78, 5.43, 4.93, 5.76, 4.80],
    },
}


def main() -> None:
    xlsx_path = ROOT / "data" / "recovered" / "mu_math_18_model_10_repeat_summary_latency.xlsx"
    dataset = load_mu_math_xlsx(xlsx_path, num_repeats=10, use_sampling_mean_latency=False)

    out_json = save_dataset_json(dataset, ROOT / "data" / "processed" / "mu_math_18_llms.json")
    out_csv = export_summary_csv(dataset, ROOT / "data" / "processed" / "mu_math_18_llms_summary.csv")

    syn = build_example_two_specialist_dataset()
    syn_json = save_dataset_json(syn, ROOT / "data" / "example" / "synthetic_3_llms.json")

    ref_path = ROOT / "data" / "recovered" / "original_fig4a_fig4b_vector_reference.json"
    ref_path.write_text(
        json.dumps(
            {"fig4a": ORIGINAL_FIG4A_VECTOR_REF, "fig4b": ORIGINAL_FIG4B_VECTOR_REF},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    print(f"Saved processed 18-LLM dataset: {out_json} ({len(dataset)} models)")
    print(f"Saved summary CSV:              {out_csv}")
    print(f"Saved synthetic example:        {syn_json} ({len(syn)} models)")
    print(f"Saved vector reference curves:  {ref_path}")


if __name__ == "__main__":
    main()
