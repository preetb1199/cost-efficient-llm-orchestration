"""Benchmark ingestion utilities for recovered XLSX/CSV/JSON model statistics.

Uses only the Python standard library (zipfile + xml.etree.ElementTree) to parse
the recovered 18-model, 10-repeat mu-MATH Excel workbook with zero external Excel
dependencies, and exports clean, schema-validated JSON and CSV files.
"""

from __future__ import annotations

import csv
import json
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .model_statistics import ModelDataset, ModelSpec

_MAIN_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"


def read_xlsx_sheet_rows(xlsx_path: str | Path, sheet_name: str = "Summary") -> List[List[str]]:
    """Read all rows of a named worksheet from an .xlsx file using Python stdlib."""
    xlsx_path = Path(xlsx_path)
    with zipfile.ZipFile(xlsx_path, "r") as zf:
        wb = ET.fromstring(zf.read("xl/workbook.xml"))
        rels = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
        rel_map = {el.attrib["Id"]: el.attrib["Target"] for el in rels}

        shared_strings: List[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            sst = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in sst.findall(f"{{{_MAIN_NS}}}si"):
                shared_strings.append(
                    "".join(t.text or "" for t in si.iter(f"{{{_MAIN_NS}}}t"))
                )

        target_xml: Optional[str] = None
        for sh in wb.findall(f".//{{{_MAIN_NS}}}sheet"):
            if sh.attrib.get("name") == sheet_name:
                rid = sh.attrib[f"{{{_REL_NS}}}id"]
                target = rel_map[rid].lstrip("/")
                target_xml = target if target.startswith("xl/") else f"xl/{target}"
                break

        if target_xml is None:
            raise KeyError(f"Worksheet '{sheet_name}' not found in {xlsx_path}.")

        sheet_root = ET.fromstring(zf.read(target_xml))
        rows_out: List[List[str]] = []
        for row_el in sheet_root.findall(f".//{{{_MAIN_NS}}}sheetData/{{{_MAIN_NS}}}row"):
            row_vals: List[str] = []
            for cell in row_el.findall(f"{{{_MAIN_NS}}}c"):
                ctype = cell.attrib.get("t", "")
                val_el = cell.find(f"{{{_MAIN_NS}}}v")
                if val_el is None:
                    is_el = cell.find(f"{{{_MAIN_NS}}}is")
                    if is_el is not None:
                        val = "".join(t.text or "" for t in is_el.iter(f"{{{_MAIN_NS}}}t"))
                    else:
                        val = ""
                elif ctype == "s":
                    val = shared_strings[int(val_el.text)]
                else:
                    val = val_el.text or ""
                row_vals.append(val)
            rows_out.append(row_vals)
        return rows_out


def load_mu_math_xlsx(
    xlsx_path: str | Path,
    num_repeats: int = 10,
    use_sampling_mean_latency: bool = False,
) -> ModelDataset:
    """Load and validate the recovered 18-LLM, 10-repeat mu-MATH workbook.

    Args:
        xlsx_path: Path to recovered `mu_math_18_model_10_repeat_summary_latency.xlsx`.
        num_repeats: Number of experimental repeats per model (default 10).
        use_sampling_mean_latency: If False (default, matching the paper and Bellman CSVs),
            uses column 'Average Latency (s)' (rounded to 2 decimals) as mean_latency_s.
            If True, uses 'Sampling Latency Mean (s)' (pooled 4-decimal sample mean).
    """
    rows = read_xlsx_sheet_rows(xlsx_path, sheet_name="Summary")
    if len(rows) < 2:
        raise ValueError(f"Empty Summary sheet in {xlsx_path}.")

    header = rows[0]
    col_idx: Dict[str, int] = {h.strip(): i for i, h in enumerate(header)}

    latency_col = (
        "Sampling Latency Mean (s)" if use_sampling_mean_latency else "Average Latency (s)"
    )
    required = [
        "Rank",
        "Model",
        "Model ID",
        "Average Accuracy",
        "Average F1",
        "Average TPR",
        "Average TNR",
        latency_col,
        "Average Cost per Question (cents)",
    ]
    for col in required:
        if col not in col_idx:
            raise KeyError(f"Missing required column '{col}' in {xlsx_path}.")

    models: List[ModelSpec] = []
    for row in rows[1:]:
        if not row or not row[0].strip():
            continue
        rep_means: List[float] = []
        rep_vars: List[float] = []
        for r in range(1, num_repeats + 1):
            m_col = f"Repeat {r} Latency (s)"
            v_col = f"Repeat {r} Latency Variance (s^2)"
            rep_means.append(float(row[col_idx[m_col]]))
            rep_vars.append(float(row[col_idx[v_col]]))

        samp_mean = (
            float(row[col_idx["Sampling Latency Mean (s)"]])
            if "Sampling Latency Mean (s)" in col_idx
            else None
        )
        samp_var = (
            float(row[col_idx["Sampling Latency Variance (s^2)"]])
            if "Sampling Latency Variance (s^2)" in col_idx
            else None
        )

        models.append(
            ModelSpec(
                rank=int(float(row[col_idx["Rank"]])),
                name=row[col_idx["Model"]].strip(),
                model_id=row[col_idx["Model ID"]].strip(),
                gamma_a=float(row[col_idx["Average TPR"]]),
                gamma_b=float(row[col_idx["Average TNR"]]),
                cost_cents=float(row[col_idx["Average Cost per Question (cents)"]]),
                mean_latency_s=float(row[col_idx[latency_col]]),
                repeat_latency_means=tuple(rep_means),
                repeat_latency_vars=tuple(rep_vars),
                accuracy=float(row[col_idx["Average Accuracy"]]),
                f1=float(row[col_idx["Average F1"]]),
                sampling_latency_mean_s=samp_mean,
                sampling_latency_var_s2=samp_var,
            )
        )

    return ModelDataset(
        models=tuple(models),
        name="mu_math_18_llms_recovered",
        provenance=f"recovered_from_workbook:{Path(xlsx_path).name}",
        notes=(
            "18 OpenRouter-callable LLMs evaluated across 10 repeats x 1,084 mu-MATH tasks "
            "(10,840 samples/model, 0 invalids)."
        ),
    )


def save_dataset_json(dataset: ModelDataset, out_path: str | Path) -> Path:
    """Serialize a validated ModelDataset to a portable, human-readable JSON file."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "name": dataset.name,
        "provenance": dataset.provenance,
        "notes": dataset.notes,
        "num_models": len(dataset),
        "models": [
            {
                "rank": m.rank,
                "name": m.name,
                "model_id": m.model_id,
                "gamma_a": m.gamma_a,
                "gamma_b": m.gamma_b,
                "cost_cents": m.cost_cents,
                "mean_latency_s": m.mean_latency_s,
                "accuracy": m.accuracy,
                "f1": m.f1,
                "sampling_latency_mean_s": m.sampling_latency_mean_s,
                "sampling_latency_var_s2": m.sampling_latency_var_s2,
                "repeat_latency_means": list(m.repeat_latency_means)
                if m.repeat_latency_means is not None
                else None,
                "repeat_latency_vars": list(m.repeat_latency_vars)
                if m.repeat_latency_vars is not None
                else None,
            }
            for m in dataset.models
        ],
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return out_path


def load_dataset_json(json_path: str | Path) -> ModelDataset:
    """Load and validate a ModelDataset from JSON."""
    payload = json.loads(Path(json_path).read_text(encoding="utf-8"))
    models = tuple(
        ModelSpec(
            rank=int(m["rank"]),
            name=str(m["name"]),
            model_id=str(m["model_id"]),
            gamma_a=float(m["gamma_a"]),
            gamma_b=float(m["gamma_b"]),
            cost_cents=float(m["cost_cents"]),
            mean_latency_s=float(m["mean_latency_s"]),
            accuracy=float(m["accuracy"]) if m.get("accuracy") is not None else None,
            f1=float(m["f1"]) if m.get("f1") is not None else None,
            sampling_latency_mean_s=(
                float(m["sampling_latency_mean_s"])
                if m.get("sampling_latency_mean_s") is not None
                else None
            ),
            sampling_latency_var_s2=(
                float(m["sampling_latency_var_s2"])
                if m.get("sampling_latency_var_s2") is not None
                else None
            ),
            repeat_latency_means=(
                tuple(float(x) for x in m["repeat_latency_means"])
                if m.get("repeat_latency_means") is not None
                else None
            ),
            repeat_latency_vars=(
                tuple(float(x) for x in m["repeat_latency_vars"])
                if m.get("repeat_latency_vars") is not None
                else None
            ),
        )
        for m in payload["models"]
    )
    return ModelDataset(
        models=models,
        name=str(payload.get("name", Path(json_path).stem)),
        provenance=str(payload.get("provenance", f"json:{Path(json_path).name}")),
        notes=str(payload.get("notes", "")),
    )


def export_summary_csv(dataset: ModelDataset, out_path: str | Path) -> Path:
    """Export core model summary statistics to CSV."""
    from .information_rates import kl_information_rates

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    i_a, i_b = kl_information_rates(dataset.gamma_a, dataset.gamma_b)
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "rank",
                "name",
                "model_id",
                "accuracy",
                "f1",
                "gamma_a_tpr",
                "gamma_b_tnr",
                "cost_cents",
                "mean_latency_s",
                "I_A_nats",
                "I_B_nats",
            ]
        )
        for idx, m in enumerate(dataset.models):
            writer.writerow(
                [
                    m.rank,
                    m.name,
                    m.model_id,
                    m.accuracy,
                    m.f1,
                    m.gamma_a,
                    m.gamma_b,
                    m.cost_cents,
                    m.mean_latency_s,
                    f"{i_a[idx]:.10f}",
                    f"{i_b[idx]:.10f}",
                ]
            )
    return out_path
