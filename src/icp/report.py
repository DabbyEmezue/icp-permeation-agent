"""Outputs: a workbook, a readable summary, and a provenance record.

The workbook mirrors the hand-built Analysis sheet so the numbers can be
checked against it column by column. Values are written as values, not
formulas: this is a record of what was computed, not a model to edit. The
config that produced it travels in the same file.

results.json is the part that matters six months from now. It carries the
raw file's SHA-256, the git commit of the code, every declared parameter,
every policy choice, and the QC verdict. That combination is what turns
"the flux was 6.20" into a claim someone else can reproduce or challenge.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from compute import PermeationResult
from qc import QCReport

FONT = "Arial"
HEADER_FILL = PatternFill("solid", fgColor="D9E2F3")
TITLE_FONT = Font(name=FONT, size=12, bold=True)
HEADER_FONT = Font(name=FONT, size=10, bold=True)
BODY_FONT = Font(name=FONT, size=10)
THIN = Side(style="thin", color="BFBFBF")
BOX = Border(bottom=THIN)


# --- provenance ------------------------------------------------------

def _git_commit(root: Path) -> Optional[str]:
    try:
        out = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"],
                             capture_output=True, text=True, timeout=5)
        if out.returncode == 0:
            dirty = subprocess.run(["git", "-C", str(root), "status", "--porcelain"],
                                   capture_output=True, text=True, timeout=5)
            suffix = "-dirty" if dirty.stdout.strip() else ""
            return out.stdout.strip() + suffix
    except Exception:
        pass
    return None


def _sha256(path: Path) -> Optional[str]:
    try:
        digest = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 16), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


def provenance(result: PermeationResult, qc: Optional[QCReport],
               root: Path) -> dict:
    """Everything needed to reproduce or challenge these numbers."""
    raw = root / result.config.raw_file
    return {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "experiment_id": result.config.experiment_id,
        "raw_file": result.config.raw_file,
        "raw_file_sha256": _sha256(raw),
        "code_commit": _git_commit(root),
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "config": result.config.model_dump(exclude_none=True),
        "config_warnings": result.config.warnings(),
        "compute_notes": result.notes,
        "qc": None if qc is None else {
            "status": qc.status,
            "blocking": qc.blocking,
            "working_loq_ppm": qc.working_loq_ppm,
            "checks": [{"name": c.name, "status": c.status, "detail": c.detail}
                       for c in qc.checks],
        },
        "results": {
            "times_h": [float(t) for t in result.times_h],
            "accumulation_umol_cm2": {
                e: [float(v) for v in result.n_umol_cm2[e]]
                for e in result.n_umol_cm2.columns
            },
            "flux": {
                e: {"J_umol_cm2_h": f.slope, "intercept_umol_cm2": f.intercept,
                    "r_squared": f.r_squared, "lag_time_h": f.lag_time_h,
                    "n_points_fitted": f.n_points, "fitted_indices": f.indices,
                    "diffusivity_cm2_s": f.diffusivity_cm2_s}
                for e, f in result.fits.items()
            },
        },
    }


# --- workbook --------------------------------------------------------

def _write_frame(ws, frame: pd.DataFrame, title: str, index_label: str,
                 number_format: str = "0.000000") -> None:
    ws["A1"] = title
    ws["A1"].font = TITLE_FONT

    ws.cell(row=3, column=1, value=index_label)
    for j, column in enumerate(frame.columns, start=2):
        ws.cell(row=3, column=j, value=str(column))
    for cell in ws[3]:
        cell.font, cell.fill, cell.border = HEADER_FONT, HEADER_FILL, BOX

    for i, (index_value, row) in enumerate(frame.iterrows(), start=4):
        cell = ws.cell(row=i, column=1, value=float(index_value))
        cell.font, cell.number_format = BODY_FONT, "0.0000"
        for j, value in enumerate(row, start=2):
            cell = ws.cell(row=i, column=j, value=float(value))
            cell.font, cell.number_format = BODY_FONT, number_format

    ws.column_dimensions["A"].width = 12
    for j in range(2, len(frame.columns) + 2):
        ws.column_dimensions[get_column_letter(j)].width = 15
    ws.freeze_panes = "B4"


def _write_summary(ws, result: PermeationResult, qc: Optional[QCReport]) -> None:
    config = result.config
    ws["A1"] = f"Permeation results: {config.experiment_id}"
    ws["A1"].font = Font(name=FONT, size=14, bold=True)

    rows = [
        ("Raw file", config.raw_file),
        ("Receiver volume (mL)", config.cell.receiver_volume_ml),
        ("Draw volume per point (mL)", config.cell.sample_draw_ml),
        ("Membrane area (cm2)", config.cell.membrane_area_cm2),
        ("Equivalent diameter (mm)", round(config.cell.diameter_mm, 2)),
        ("Membrane thickness (um)", config.cell.membrane_thickness_um or "not declared"),
        ("Dilution factor", config.dilution_factor),
        ("Baseline subtraction", config.policy.baseline_subtract),
        ("Below-LOQ policy", config.policy.below_loq),
        ("Fit window", config.policy.fit_window),
        ("QC status", qc.status if qc else "not run"),
    ]
    for i, (label, value) in enumerate(rows, start=3):
        ws.cell(row=i, column=1, value=label).font = HEADER_FONT
        ws.cell(row=i, column=2, value=value).font = BODY_FONT

    start = len(rows) + 5
    ws.cell(row=start - 1, column=1, value="Flux").font = TITLE_FONT
    headers = ["Element", "J (umol/cm2/h)", "R2", "Lag (h)", "Points fitted",
               "D (cm2/s)"]
    for j, header in enumerate(headers, start=1):
        cell = ws.cell(row=start, column=j, value=header)
        cell.font, cell.fill, cell.border = HEADER_FONT, HEADER_FILL, BOX

    for i, (element, fit) in enumerate(result.fits.items(), start=start + 1):
        values = [element, fit.slope, fit.r_squared, fit.lag_time_h,
                  fit.n_points, fit.diffusivity_cm2_s]
        for j, value in enumerate(values, start=1):
            cell = ws.cell(row=i, column=j,
                           value=value if value is not None else "n/a")
            cell.font = BODY_FONT
            if j in (2, 3, 4):
                cell.number_format = "0.0000"
            if j == 6 and value is not None:
                cell.number_format = "0.00E+00"

    ws.column_dimensions["A"].width = 30
    for letter in "BCDEF":
        ws.column_dimensions[letter].width = 16


def _write_qc(ws, qc: QCReport) -> None:
    ws["A1"] = "Quality checks"
    ws["A1"].font = TITLE_FONT
    for j, header in enumerate(["Check", "Status", "Detail"], start=1):
        cell = ws.cell(row=3, column=j, value=header)
        cell.font, cell.fill, cell.border = HEADER_FONT, HEADER_FILL, BOX

    for i, check in enumerate(qc.checks, start=4):
        for j, value in enumerate([check.name, check.status, check.detail], start=1):
            cell = ws.cell(row=i, column=j, value=value)
            cell.font = BODY_FONT
            cell.alignment = Alignment(vertical="top", wrap_text=(j == 3))

    row = len(qc.checks) + 6
    ws.cell(row=row, column=1,
            value="'not_assessed' means the check could not be run, "
                  "not that it passed.").font = Font(name=FONT, size=9, italic=True)
    ws.column_dimensions["A"].width = 26
    ws.column_dimensions["B"].width = 14
    ws.column_dimensions["C"].width = 90


def write_workbook(result: PermeationResult, qc: Optional[QCReport],
                   path: Path) -> Path:
    wb = Workbook()
    _write_summary(wb.active, result, qc)
    wb.active.title = "Summary"

    if qc is not None:
        _write_qc(wb.create_sheet("QC"), qc)

    frames = [
        ("Concentrations", result.concentrations, "Measured concentration (ppm)",
         "0.000000"),
        ("Delta", result.delta, "Baseline-corrected concentration (ppm)", "0.000000"),
        ("Mass", result.mass_mg, "Cumulative mass permeated (mg)", "0.000000"),
        ("Q", result.q_mg_cm2, "Permeation per unit area (mg/cm2)", "0.000000"),
        ("Molar", result.n_umol_cm2, "Permeation per unit area (umol/cm2)", "0.0000"),
    ]
    for name, frame, title, fmt in frames:
        _write_frame(wb.create_sheet(name), frame, title, "Time (h)", fmt)

    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)
    return path


# --- markdown --------------------------------------------------------

def write_markdown(result: PermeationResult, qc: Optional[QCReport],
                   prov: dict, path: Path, figures: Optional[Dict[str, Path]] = None) -> Path:
    config = result.config
    lines = [
        f"# {config.experiment_id}",
        "",
        f"Generated {prov['generated_utc']} from `{config.raw_file}`.",
        "",
        "## Setup",
        "",
        "| Parameter | Value |",
        "|---|---|",
        f"| Receiver volume | {config.cell.receiver_volume_ml} mL |",
        f"| Draw per timepoint | {config.cell.sample_draw_ml} mL |",
        f"| Membrane area | {config.cell.membrane_area_cm2} cm2 "
        f"({config.cell.diameter_mm:.1f} mm equivalent diameter) |",
        f"| Dilution factor | {config.dilution_factor:g}x |",
        f"| Timepoints (h) | {[t for _, t in config.timepoints]} |",
        f"| Below-LOQ policy | {config.policy.below_loq} |",
        f"| Baseline subtraction | {config.policy.baseline_subtract} |",
        "",
    ]

    if qc is not None:
        lines += ["## Quality", "", f"**{qc.status.upper()}**", ""]
        for check in qc.checks:
            lines.append(f"- `{check.status}` **{check.name}** — {check.detail}")
        if qc.not_assessed:
            lines += ["", "Checks that could not be run (not the same as passing): "
                      + ", ".join(c.name for c in qc.not_assessed)]
        lines.append("")

    lines += ["## Flux", "",
              "| Element | J (umol/cm2/h) | R2 | Lag (h) | Points fitted |",
              "|---|---|---|---|---|"]
    for element, fit in result.fits.items():
        r2 = "n/a" if fit.r_squared != fit.r_squared else f"{fit.r_squared:.4f}"
        lag = "n/a" if fit.lag_time_h != fit.lag_time_h else f"{fit.lag_time_h:.3f}"
        lines.append(f"| {element} | {fit.slope:.4f} | {r2} | {lag} | {fit.n_points} |")
    lines.append("")

    if result.notes:
        lines += ["### Notes", ""] + [f"- {n}" for n in result.notes] + [""]

    lines += ["## Accumulated permeation (umol/cm2)", "",
              result.n_umol_cm2.round(4).to_markdown(), ""]

    if figures:
        lines += ["## Figures", ""]
        for name, figure_path in figures.items():
            lines.append(f"![{name}]({Path(figure_path).name})")
        lines.append("")

    lines += [
        "## Provenance",
        "",
        f"- Raw file SHA-256: `{prov['raw_file_sha256']}`",
        f"- Code commit: `{prov['code_commit'] or 'not a git repository'}`",
        f"- Python {prov['python']}, pandas {prov['pandas']}",
        "",
        "Every parameter above was declared by the operator and is not "
        "recoverable from the instrument export.",
        "",
    ]

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))
    return path


# --- entry point -----------------------------------------------------

def write_all(result: PermeationResult, qc: Optional[QCReport], outdir: Path,
              root: Path, figures: Optional[Dict[str, Path]] = None) -> Dict[str, Path]:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    prov = provenance(result, qc, Path(root))

    json_path = outdir / "results.json"
    json_path.write_text(json.dumps(prov, indent=2, default=str))

    return {
        "workbook": write_workbook(result, qc, outdir / "results.xlsx"),
        "report": write_markdown(result, qc, prov, outdir / "report.md", figures),
        "provenance": json_path,
    }


if __name__ == "__main__":
    import sys

    from compute import compute
    from config import load_config
    from parse import load
    from qc import run_qc

    ROOT = Path(__file__).resolve().parents[2]
    cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else "runs/example.yaml")
    run = load(cfg.raw_file)
    report = run_qc(run, cfg)
    res = compute(run.concentrations, cfg, loq=pd.Series(report.working_loq_ppm))

    written = write_all(res, report, ROOT / "outputs" / cfg.experiment_id, ROOT)
    for name, p in written.items():
        print(f"{name:12s} {p}")