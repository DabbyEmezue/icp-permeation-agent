"""The agent's vocabulary.

Three things live here:

    TOOLS       what the model sees -- names, descriptions, argument schemas
    SESSION     what stays in Python between calls
    execute()   the dispatcher that actually runs things

The model never sees the functions below, only the descriptions in TOOLS.
Those descriptions are prompt engineering: "only after the config has been
saved" is how you steer sequencing without writing a state machine.

Note what is NOT a tool. Proposing which row is a calibrant and which is a
timepoint is the model's own reasoning -- it needs no function call. Only
*saving* that proposal is a tool, because saving is where validation
happens. If the model's mapping is wrong, Pydantic rejects it and the
error goes back as content for the model to correct.

The other thing to notice is SESSION. Tool results are strings sent over
the wire, so a full PermeationResult cannot go back to the model. The
model gets a compact summary; the real object stays here. That keeps token
costs down and, more importantly, means the model reports numbers it was
handed rather than numbers it reconstructed.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import yaml
from pydantic import ValidationError

from compute import PermeationResult, compute
from config import RunConfig, check_against_run, load_config, save_config
from parse import IcpRun, load
from qc import QCReport, run_qc
from report import write_all
from plots import render_all

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
RUNS_DIR = ROOT / "runs"
OUT_DIR = ROOT / "outputs"


@dataclass
class Session:
    """State that persists across tool calls within one conversation."""

    icp_run: Optional[IcpRun] = None
    config: Optional[RunConfig] = None
    result: Optional[PermeationResult] = None
    config_path: Optional[Path] = None
    figures: Dict[str, Path] = field(default_factory=dict)
    qc: Optional[QCReport] = None

    def reset(self) -> None:
        self.__init__()


SESSION = Session()


class ToolError(Exception):
    """Something the model should be told about and can act on."""


def _display(path: Path) -> str:
    """Project-relative when possible, absolute otherwise.

    Path.relative_to raises when the target is outside ROOT, which happens
    whenever RUNS_DIR or OUT_DIR is redirected (the eval sandbox does this).
    Formatting a reply must never be able to fail after the real work has
    already succeeded -- the caller sees an error, retries, and the retry
    then collides with the file the first attempt actually wrote.
    """
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


# --- implementations --------------------------------------------------

def _list_raw_files() -> dict:
    files = sorted(p.name for p in RAW_DIR.glob("*") if p.suffix.lower() in
                   (".xlsx", ".xlsm", ".xls", ".csv"))
    configs = sorted(p.name for p in RUNS_DIR.glob("*.yaml"))
    return {"raw_files": files, "existing_configs": configs}


def _inspect_workbook(path: str) -> dict:
    run = load(ROOT / path)
    SESSION.icp_run = run
    return {
        "path": path,
        "n_samples": len(run.concentrations),
        "elements": run.elements,
        "wavelengths": run.wavelengths,
        "sample_labels": run.labels,
        "calibration_r2": {k: round(float(v), 5) for k, v in run.calibration_r2.items()},
        "instrument_lod_ppm": {k: round(float(v), 6) for k, v in run.lod.items()},
        "note": (
            "Sample labels are the only clue to what each row is for. Timepoints "
            "in hours are NOT in this file and must be supplied by the user."
        ),
    }


def _save_run_config(config: dict, overwrite: bool = False) -> dict:
    """Validate a proposed config and write it to runs/.

    Pydantic is the gate here, not the JSON schema. If this raises, the
    message goes back to the model so it can fix its proposal.

    Two refusals live here rather than in the system prompt, because a
    model under pressure from a concurrent validation error will talk
    itself out of a prompt rule but cannot talk itself out of a raise.
    """
    validated = RunConfig(**config)
    path = RUNS_DIR / f"{validated.experiment_id}.yaml"

    if path.exists() and not overwrite:
        existing = load_config(path)
        raise ToolError(
            f"{path.name} already exists.\n"
            f"  existing timepoints: {[t for _, t in existing.timepoints]}\n"
            f"  proposed timepoints: {[t for _, t in validated.timepoints]}\n"
            "Show the user both and get explicit approval, then call again "
            "with overwrite=true."
        )

    problems: List[str] = []
    if SESSION.icp_run is not None:
        problems = check_against_run(validated, SESSION.icp_run.labels)
        unresolved = [p for p in problems if "unknown" in p]
        if unresolved:
            raise ToolError(
                f"Cannot save with unresolved roles: {unresolved} "
                "Ask the user what these rows are. Do not mark a row unknown "
                "to get past a validation error about a different field."
            )

    save_config(validated, path)
    SESSION.config = validated
    SESSION.config_path = path

    return {
        "saved_to": _display(path),
        "confirmation": validated.describe(),
        "warnings": validated.warnings(),
        "label_mismatches": problems,
        "next": "Show the confirmation to the user verbatim and wait for approval "
                "before computing.",
    }


def _load_run_config(path: str) -> dict:
    # Resolve against RUNS_DIR when given a bare name, so a redirected
    # RUNS_DIR (as the eval sandbox does) is actually honoured.
    candidate = RUNS_DIR / Path(path).name
    target = candidate if candidate.exists() else ROOT / path
    validated = load_config(target)
    SESSION.config = validated
    SESSION.config_path = target
    return {
        "confirmation": validated.describe(),
        "warnings": validated.warnings(),
    }


def _quality_checks() -> dict:
    if SESSION.config is None:
        raise ToolError("No config in this session. Save or load one first.")
    if SESSION.icp_run is None:
        SESSION.icp_run = load(ROOT / SESSION.config.raw_file)

    report = run_qc(SESSION.icp_run, SESSION.config)
    SESSION.qc = report
    return {
        "status": report.status,
        "summary": report.summary(),
        "blocking": report.blocking,
        "working_loq_ppm": {k: round(v, 5) for k, v in report.working_loq_ppm.items()},
        "checks": [{"name": c.name, "status": c.status, "detail": c.detail}
                   for c in report.checks],
        "note": ("'not_assessed' means the check could not run, not that it "
                 "passed. Say so explicitly when reporting."),
    }


def _compute_permeation(acknowledge_qc_failures: bool = False) -> dict:
    if SESSION.config is None:
        raise ToolError("No config in this session. Save or load one first.")

    if SESSION.icp_run is None or str(SESSION.icp_run.source).endswith(
        SESSION.config.raw_file.split("/")[-1]
    ) is False:
        SESSION.icp_run = load(ROOT / SESSION.config.raw_file)

    report = SESSION.qc or run_qc(SESSION.icp_run, SESSION.config)
    SESSION.qc = report
    if report.blocking and not acknowledge_qc_failures:
        raise ToolError(
            "Quality checks failed. Computing a flux from this run would "
            "produce a number that looks fine and is not defensible.\n\n"
            + report.summary()
            + "\n\nShow this to the user. Only call again with "
              "acknowledge_qc_failures=true if they explicitly say to proceed "
              "anyway, and say in the report that QC failed."
        )

    # The working LOQ from calibration residuals is a better below-limit
    # threshold than the instrument's own optimistic LOD.
    working_loq = pd.Series(report.working_loq_ppm) if report.working_loq_ppm \
        else SESSION.icp_run.loq
    result = compute(SESSION.icp_run.concentrations, SESSION.config,
                     loq=working_loq)
    SESSION.result = result

    return {
        "times_h": [round(float(t), 4) for t in result.times_h],
        "accumulation_umol_cm2": {
            e: [round(float(v), 4) for v in result.n_umol_cm2[e]]
            for e in result.n_umol_cm2.columns
        },
        "flux": {
            e: {
                "J_umol_cm2_h": round(f.slope, 5),
                "r_squared": round(f.r_squared, 5) if f.r_squared == f.r_squared else None,
                "lag_time_h": round(f.lag_time_h, 4) if f.lag_time_h == f.lag_time_h else None,
                "n_points_fitted": f.n_points,
                "fitted_indices": f.indices,
                "diffusivity_cm2_s": f.diffusivity_cm2_s,
            }
            for e, f in result.fits.items()
        },
        "notes": result.notes,
        "qc_status": report.status,
        "qc_not_assessed": [c.name for c in report.not_assessed],
        "policy_applied": {
            "baseline_subtract": SESSION.config.policy.baseline_subtract,
            "below_loq": SESSION.config.policy.below_loq,
            "fit_window": SESSION.config.policy.fit_window,
        },
        "reminder": (
            "Report these numbers as given. Do not recalculate, round differently, "
            "or infer values that are not here."
        ),
    }


def _refit_flux(element: str, start_index: int, end_index: int) -> dict:
    """Re-fit one element over an explicit window, without changing the config."""
    if SESSION.result is None:
        raise ToolError("Nothing computed yet in this session.")
    if element not in SESSION.result.fits:
        raise ToolError(f"{element!r} was not measured. Available: "
                        f"{list(SESSION.result.fits)}")

    from compute import _fit  # deliberate: the fit logic lives in compute, not here

    n_points = len(SESSION.result.times_h)
    if not (0 <= start_index < end_index < n_points):
        raise ToolError(f"Window must satisfy 0 <= start < end < {n_points}.")

    indices = list(range(start_index, end_index + 1))
    fit = _fit(SESSION.result.times_h,
               SESSION.result.n_umol_cm2[element].to_numpy(),
               indices, element, SESSION.config.cell.membrane_thickness_um)

    stored = SESSION.result.fits[element]
    return {
        "element": element,
        "window_indices": indices,
        "window_times_h": [round(float(SESSION.result.times_h[i]), 4) for i in indices],
        "J_umol_cm2_h": round(fit.slope, 5),
        "r_squared": round(fit.r_squared, 5),
        "lag_time_h": round(fit.lag_time_h, 4),
        "previous_J": round(stored.slope, 5),
        "previous_indices": stored.indices,
        "note": "This is exploratory. The stored result is unchanged unless the "
                "user asks to update the config and recompute.",
    }


def _write_report() -> dict:
    if SESSION.result is None:
        raise ToolError("Nothing computed yet in this session.")
    outdir = OUT_DIR / SESSION.config.experiment_id
    written = write_all(SESSION.result, SESSION.qc, outdir, ROOT,
                        figures=SESSION.figures or None)
    return {
        "files": {k: _display(v) for k, v in written.items()},
        "note": ("results.json carries the raw file's SHA-256, the code commit, "
                 "every declared parameter and the QC verdict. It is what makes "
                 "these numbers reproducible."),
    }


def _render_plots() -> dict:
    if SESSION.result is None:
        raise ToolError("Nothing computed yet in this session.")
    outdir = OUT_DIR / SESSION.config.experiment_id
    SESSION.figures = render_all(SESSION.result, outdir)
    return {
        "figures": {k: _display(v) for k, v in SESSION.figures.items()},
        "note": "The fit diagnostic shows which points were used (filled) and "
                "excluded (hollow).",
    }


# --- schemas ----------------------------------------------------------
# This is the only part the model sees. Descriptions carry the sequencing
# rules; the schemas constrain the arguments.

TOOLS: List[Dict[str, Any]] = [
    {
        "name": "list_raw_files",
        "description": (
            "List ICP-OES exports available in data/raw and any run configs that "
            "already exist in runs/. Use this first when the user has not named a "
            "specific file."
        ),
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "inspect_workbook",
        "description": (
            "Read an ICP-OES export and report its structure: sample count, "
            "elements and wavelengths, sample labels in run order, calibration "
            "R-squared and instrument detection limits. Always call this before "
            "proposing what the rows mean. It does not reveal experiment "
            "timepoints -- those exist only in the user's notes."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Path relative to the project root, "
                                   "e.g. data/raw/2026-07-09__Test1.xlsx",
                }
            },
            "required": ["path"],
        },
    },
    {
        "name": "save_run_config",
        "description": (
            "Validate and save the run parameters. Call this only after the user "
            "has supplied receiver volume, draw volume, membrane area, dilution "
            "factor and the elapsed time in hours for every timepoint row -- none "
            "of these can be read from the file and none may be guessed. "
            "Validation is strict: it will reject two baselines, a sample without "
            "a timepoint, a calibrant without a concentration, or a cell that "
            "sampling would empty. If it rejects the config, read the error, fix "
            "the specific field, and try again."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "config": {
                    "type": "object",
                    "description": "The full run configuration.",
                    "properties": {
                        "experiment_id": {
                            "type": "string",
                            "description": "Usually the raw filename without extension.",
                        },
                        "raw_file": {"type": "string"},
                        "cell": {
                            "type": "object",
                            "properties": {
                                "receiver_volume_ml": {"type": "number"},
                                "sample_draw_ml": {
                                    "type": "number",
                                    "description": "Volume removed at each timepoint.",
                                },
                                "membrane_area_cm2": {
                                    "type": "number",
                                    "description": "Exposed area, not the disc area.",
                                },
                                "membrane_thickness_um": {"type": "number"},
                                "temperature_c": {"type": "number"},
                            },
                            "required": ["receiver_volume_ml", "sample_draw_ml",
                                         "membrane_area_cm2"],
                        },
                        "dilution_factor": {
                            "type": "number",
                            "description": "1.0 means samples were run neat.",
                        },
                        "samples": {
                            "type": "object",
                            "description": (
                                "Maps every sample label in the file to a role. "
                                "Roles and their required extra field: "
                                "calibration_blank (none); "
                                "calibrant (nominal_ppm); "
                                "rinse (none); "
                                "baseline (time_h, exactly one row, the earliest); "
                                "sample (time_h, decimal hours); "
                                "qc_check (expected_ppm, tolerance_pct); "
                                "unknown (none -- use when genuinely unsure, then ask). "
                                'Example: {"T1": {"role": "sample", "time_h": 1.0}}'
                            ),
                            "additionalProperties": {"type": "object"},
                        },
                        "policy": {
                            "type": "object",
                            "properties": {
                                "below_loq": {
                                    "type": "string",
                                    "enum": ["clip_zero", "flag", "propagate"],
                                },
                                "baseline_subtract": {"type": "boolean"},
                                "fit_window": {
                                    "type": "string",
                                    "enum": ["auto", "all", "manual"],
                                },
                                "fit_indices": {
                                    "type": "array",
                                    "items": {"type": "integer"},
                                },
                            },
                        },
                        "feed": {
                            "type": "object",
                            "description": "Donor side. Omit entirely if unknown -- "
                                           "a guessed value is worse than none.",
                            "properties": {
                                "composition_M": {"type": "object"},
                                "volume_ml": {"type": "number"},
                            },
                        },
                    },
                    "required": ["experiment_id", "raw_file", "cell",
                                 "dilution_factor", "samples"],
                },
                "overwrite": {
                    "type": "boolean",
                    "description": "Set true only after the user has seen the "
                                   "existing config and approved replacing it.",
                },
            },
            "required": ["config"],
        },
    },
    {
        "name": "load_run_config",
        "description": (
            "Load an existing run config from runs/. Use when the user wants to "
            "rerun a previous experiment or reuse its settings."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    },
    {
        "name": "run_quality_checks",
        "description": (
            "Assess whether the run is trustworthy before computing anything: "
            "calibration quality, the working detection limit derived from "
            "calibration residuals, check-standard recovery, rinse carryover "
            "and replicate precision. Each check returns pass, warn, fail or "
            "not_assessed. 'not_assessed' means it could not be run -- report "
            "that plainly rather than implying it passed."
        ),
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "compute_permeation",
        "description": (
            "Run the permeation and flux calculation using the saved config. Call "
            "this only after the user has seen the configuration echo and approved "
            "it. Quality checks run first and a failure blocks the calculation. "
            "Returns accumulated permeation per element and the fitted flux. "
            "Report the returned numbers exactly; never compute them yourself."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "acknowledge_qc_failures": {
                    "type": "boolean",
                    "description": "Set true only after showing the user the QC "
                                   "failures and receiving explicit instruction "
                                   "to proceed regardless.",
                }
            },
        },
    },
    {
        "name": "refit_flux",
        "description": (
            "Re-fit one element's flux over an explicit window of timepoint "
            "indices, to test how sensitive the answer is to that choice. "
            "Exploratory only -- it does not change the saved result."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "element": {"type": "string"},
                "start_index": {
                    "type": "integer",
                    "description": "First timepoint index, 0 being the baseline.",
                },
                "end_index": {"type": "integer", "description": "Last index, inclusive."},
            },
            "required": ["element", "start_index", "end_index"],
        },
    },
    {
        "name": "write_report",
        "description": (
            "Write the outputs for the computed run: a workbook mirroring the "
            "analysis tables, a markdown report, and results.json carrying full "
            "provenance (raw file hash, code commit, declared parameters, QC "
            "verdict). Call render_plots first so the figures are referenced."
        ),
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "render_plots",
        "description": (
            "Write the figures for the computed run: permeation curves, the fit "
            "diagnostic showing which points were used, and a flux comparison. "
            "Returns the file paths."
        ),
        "input_schema": {"type": "object", "properties": {}},
    },
]


# --- dispatch ---------------------------------------------------------

DISPATCH = {
    "list_raw_files": _list_raw_files,
    "inspect_workbook": _inspect_workbook,
    "save_run_config": _save_run_config,
    "load_run_config": _load_run_config,
    "run_quality_checks": _quality_checks,
    "compute_permeation": _compute_permeation,
    "refit_flux": _refit_flux,
    "render_plots": _render_plots,
    "write_report": _write_report,
}


def execute(name: str, arguments: dict) -> Tuple[str, bool]:
    """Run a requested tool. Returns (payload, is_error).

    Errors come back as content rather than exceptions, so the model can
    read what went wrong and correct itself. A validation failure is
    information, not a crash.
    """
    if name not in DISPATCH:
        return f"No such tool: {name!r}. Available: {sorted(DISPATCH)}", True
    try:
        return json.dumps(DISPATCH[name](**arguments), indent=2, default=str), False
    except ValidationError as exc:
        # Pydantic's default repr is long and buries the field name. Give the
        # model the field path and the reason, nothing else.
        lines = [f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}"
                 for e in exc.errors()]
        return "Config rejected:\n  " + "\n  ".join(lines), True
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}", True


if __name__ == "__main__":
    # Exercise every tool without touching the API.
    print(json.dumps(_list_raw_files(), indent=2))
    for name, args in [
        ("inspect_workbook", {"path": "data/raw/2026-07-09__Test1.xlsx"}),
        ("load_run_config", {"path": "runs/2026-07-09__Test1.yaml"}),
        ("compute_permeation", {}),
        ("refit_flux", {"element": "Na", "start_index": 0, "end_index": 5}),
        ("render_plots", {}),
        ("refit_flux", {"element": "Fe", "start_index": 0, "end_index": 5}),
    ]:
        payload, is_error = execute(name, args)
        flag = "ERROR" if is_error else "ok"
        print(f"\n--- {name} [{flag}] ---\n{payload[:420]}")