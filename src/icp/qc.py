"""Did the run pass, and how do we know?

Five checks, each returning pass / warn / fail / not_assessed. The last of
those matters as much as the others: a run with no check standard is not
the same as a run whose check standard passed, and the report must be able
to say so rather than quietly assessing fewer things.

Only 'fail' blocks computation. 'warn' is information the researcher
should see and may reasonably proceed past.

On detection limits. The instrument reports an LOD per element -- for this
dataset, 0.00075 ppm for Na. That is an idealised figure from the
calibration model. The working limit, derived from how far the standards
actually fell from the fitted line, is around 0.07 ppm: roughly a hundred
times higher. Reporting a value as detected because it exceeds the
instrument LOD, when it sits below the working LOQ, overstates what the
measurement supports.

The working limit is computed only from the low decade of the curve
(standards at or below one tenth of the top standard). Absolute residuals
scale with concentration, so including a 10 ppm point in a limit-of-
detection estimate inflates it by an order of magnitude and makes the
method useless.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional

import numpy as np
import pandas as pd

from config import RunConfig
from parse import IcpRun

Status = Literal["pass", "warn", "fail", "not_assessed"]

# --- thresholds. Visible and editable on purpose. --------------------
R2_WARN = 0.999
R2_FAIL = 0.995
RECOVERY_WARN_PCT = 10.0        # beyond the config's own tolerance
RECOVERY_FAIL_PCT = 25.0
RSD_WARN_PCT = 5.0
RSD_FAIL_PCT = 15.0
MIN_STANDARDS_FOR_LOQ = 3


@dataclass
class CheckResult:
    name: str
    status: Status
    detail: str
    data: dict = field(default_factory=dict)

    def __repr__(self) -> str:
        return f"{self.name}: {self.status.upper()} -- {self.detail}"


@dataclass
class QCReport:
    checks: List[CheckResult]
    working_loq_ppm: Dict[str, float] = field(default_factory=dict)

    @property
    def failures(self) -> List[CheckResult]:
        return [c for c in self.checks if c.status == "fail"]

    @property
    def warnings(self) -> List[CheckResult]:
        return [c for c in self.checks if c.status == "warn"]

    @property
    def not_assessed(self) -> List[CheckResult]:
        return [c for c in self.checks if c.status == "not_assessed"]

    @property
    def blocking(self) -> bool:
        return bool(self.failures)

    @property
    def status(self) -> Status:
        for level in ("fail", "warn"):
            if any(c.status == level for c in self.checks):
                return level
        return "pass" if all(c.status == "pass" for c in self.checks) else "pass"

    def summary(self) -> str:
        lines = [f"QC: {self.status.upper()}"]
        for check in self.checks:
            mark = {"pass": "  ok  ", "warn": "  !   ",
                    "fail": " FAIL ", "not_assessed": "  --  "}[check.status]
            lines.append(f"{mark}{check.name}: {check.detail}")
        return "\n".join(lines)


# --- helpers ---------------------------------------------------------

def _calibrants(config: RunConfig) -> Dict[str, float]:
    """label -> nominal ppm, including the blank at zero."""
    out = {}
    for label, spec in config.samples.items():
        role = getattr(spec, "role", None)
        if role == "calibrant":
            out[label] = spec.nominal_ppm
        elif role == "calibration_blank":
            out[label] = 0.0
    return out


def _row(concentrations: pd.DataFrame, label: str) -> Optional[pd.Series]:
    match = concentrations[concentrations["sample"] == label]
    return None if match.empty else match.iloc[0]


# --- checks ----------------------------------------------------------

def _check_calibration_r2(run: IcpRun) -> CheckResult:
    r2 = {e: float(run.calibration_r2.get(e, np.nan)) for e in run.elements}
    usable = {e: v for e, v in r2.items() if np.isfinite(v)}
    if not usable:
        return CheckResult("calibration_r2", "not_assessed",
                           "No calibration diagnostics in this export.")

    worst_element = min(usable, key=usable.get)
    worst = usable[worst_element]
    detail = ", ".join(f"{e} {v:.5f}" for e, v in sorted(usable.items(), key=lambda kv: kv[1]))

    if worst < R2_FAIL:
        return CheckResult("calibration_r2", "fail",
                           f"{worst_element} R2 {worst:.5f} below {R2_FAIL}. {detail}",
                           {"r2": usable})
    if worst < R2_WARN:
        return CheckResult("calibration_r2", "warn",
                           f"{worst_element} R2 {worst:.5f} below {R2_WARN}. {detail}",
                           {"r2": usable})
    return CheckResult("calibration_r2", "pass", detail, {"r2": usable})


def _working_limits(run: IcpRun, config: RunConfig):
    """Working LOD and LOQ from residuals of the low decade of the curve.

    LOD = 3.3 s / m, LOQ = 10 s / m, with s the residual standard deviation
    and m the slope of measured against nominal. Standards above one tenth
    of the top standard are excluded: their absolute residuals are larger
    simply because the values are larger, and including them inflates the
    estimate by roughly an order of magnitude.
    """
    calibrants = _calibrants(config)
    if len(calibrants) < MIN_STANDARDS_FOR_LOQ:
        return None, None

    top = max(calibrants.values())
    low = {l: n for l, n in calibrants.items() if n <= top / 10} if top > 0 else calibrants
    if len(low) < MIN_STANDARDS_FOR_LOQ:
        low = calibrants

    lod, loq = {}, {}
    for element in run.elements:
        pairs = []
        for label, nominal in low.items():
            row = _row(run.concentrations, label)
            if row is not None and np.isfinite(row[element]):
                pairs.append((nominal, float(row[element])))
        if len(pairs) < MIN_STANDARDS_FOR_LOQ:
            continue
        x = np.array([p[0] for p in pairs])
        y = np.array([p[1] for p in pairs])
        slope, intercept = np.polyfit(x, y, 1)
        if slope <= 0:
            continue
        residual_sd = float((y - (slope * x + intercept)).std(ddof=2))
        lod[element] = 3.3 * residual_sd / slope
        loq[element] = 10.0 * residual_sd / slope
    return lod, loq


def _check_working_limits(run: IcpRun, loq: Dict[str, float]) -> CheckResult:
    if not loq:
        return CheckResult("working_limits", "not_assessed",
                           "Too few calibration standards to derive a working limit.")

    ratios = {e: loq[e] / float(run.lod[e])
              for e in loq if e in run.lod and float(run.lod[e]) > 0}
    detail = ", ".join(f"{e} {v:.4f} ppm" for e, v in sorted(loq.items()))
    if ratios:
        worst = max(ratios, key=ratios.get)
        detail += (f" (working LOQ for {worst} is {ratios[worst]:.0f}x the "
                   f"instrument LOD)")
    return CheckResult("working_limits", "pass", detail,
                       {"loq_ppm": loq, "ratio_to_instrument_lod": ratios})


def _check_recovery(run: IcpRun, config: RunConfig) -> CheckResult:
    entries = [(l, s) for l, s in config.samples.items()
               if getattr(s, "role", None) == "qc_check"]
    if not entries:
        return CheckResult("check_standard_recovery", "not_assessed",
                           "No check standard in this run. Accuracy was not "
                           "verified against a known value.")

    worst_status: Status = "pass"
    details, data = [], {}
    for label, spec in entries:
        row = _row(run.concentrations, label)
        if row is None or not spec.expected_ppm:
            details.append(f"{label}: no expected value declared")
            worst_status = "warn" if worst_status == "pass" else worst_status
            continue
        for element, expected in spec.expected_ppm.items():
            measured = float(row[element])
            recovery = 100.0 * measured / expected
            deviation = abs(recovery - 100.0)
            data[f"{label}:{element}"] = round(recovery, 1)
            details.append(f"{label} {element} {recovery:.1f}%")
            if deviation > RECOVERY_FAIL_PCT:
                worst_status = "fail"
            elif deviation > max(spec.tolerance_pct, RECOVERY_WARN_PCT) and worst_status != "fail":
                worst_status = "warn"
            elif deviation > spec.tolerance_pct and worst_status == "pass":
                worst_status = "warn"
    return CheckResult("check_standard_recovery", worst_status,
                       "; ".join(details), data)


def _check_carryover(run: IcpRun, config: RunConfig,
                     loq: Dict[str, float]) -> CheckResult:
    rinses = [l for l, s in config.samples.items()
              if getattr(s, "role", None) == "rinse"]
    if not rinses or not loq:
        return CheckResult("rinse_carryover", "not_assessed",
                           "No rinse row, or no working limit to compare against.")

    offenders, worst = [], 0.0
    for label in rinses:
        for _, row in run.concentrations[
                run.concentrations["sample"] == label].iterrows():
            for element, limit in loq.items():
                value = float(row[element])
                if value > limit:
                    offenders.append(f"{label} {element} {value:.4f} ppm "
                                     f"(LOQ {limit:.4f})")
                worst = max(worst, value / limit if limit else 0.0)

    if offenders:
        return CheckResult("rinse_carryover", "fail",
                           "Rinse above the working limit: " + "; ".join(offenders),
                           {"offenders": offenders})
    return CheckResult("rinse_carryover", "pass",
                       f"All rinses below the working limit "
                       f"(highest was {worst:.2f} of LOQ).")


def _check_precision(run: IcpRun, config: RunConfig,
                     loq: Dict[str, float]) -> CheckResult:
    if run.rsd.empty:
        return CheckResult("replicate_precision", "not_assessed",
                           "No replicate RSD in this export.")

    # RSD is meaningless near zero, so only judge element/sample pairs whose
    # concentration is above the working limit. Without this, a blank reading
    # 0.0001 +/- 0.0001 ppm looks like a 100% precision failure.
    timepoint_labels = [label for label, _ in config.timepoints]
    flagged, worst = [], 0.0
    for label in timepoint_labels:
        rows = run.concentrations.index[run.concentrations["sample"] == label]
        if rows.empty:
            continue
        i = rows[0]
        for element in run.elements:
            if element not in run.rsd.columns or element not in loq:
                continue
            if float(run.concentrations.at[i, element]) < loq[element]:
                continue
            rsd = float(run.rsd.at[i, element])
            worst = max(worst, rsd)
            if rsd > RSD_WARN_PCT:
                flagged.append(f"{label} {element} {rsd:.1f}%")

    if not flagged:
        return CheckResult("replicate_precision", "pass",
                           f"All quantifiable readings within {RSD_WARN_PCT}% RSD "
                           f"(worst {worst:.1f}%).")
    status: Status = "fail" if worst > RSD_FAIL_PCT else "warn"
    return CheckResult("replicate_precision", status,
                       "Above-LOQ readings with poor precision: " + "; ".join(flagged),
                       {"flagged": flagged, "worst_rsd_pct": round(worst, 2)})


# --- entry point -----------------------------------------------------

def run_qc(run: IcpRun, config: RunConfig) -> QCReport:
    """Assess the run. Nothing here depends on the permeation maths."""
    _, loq = _working_limits(run, config)
    loq = loq or {}
    checks = [
        _check_calibration_r2(run),
        _check_working_limits(run, loq),
        _check_recovery(run, config),
        _check_carryover(run, config, loq),
        _check_precision(run, config, loq),
    ]
    return QCReport(checks=checks, working_loq_ppm=loq)


if __name__ == "__main__":
    import sys
    from config import load_config
    from parse import load

    cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else "runs/example.yaml")
    print(run_qc(load(cfg.raw_file), cfg).summary())