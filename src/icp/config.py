"""The parameters the instrument file cannot tell you.

Receiver volume, draw volume, membrane area and dilution factor are facts
about your rig. Timepoints are facts about your afternoon. None of them
appear anywhere in an ICP-OES export, and all of them change the answer.

Dilution factor and area in particular are pure multipliers on the final
flux, so getting one wrong produces a beautiful straight line with a high
R-squared and a number that is wrong by that factor. Nothing downstream
can detect it. That is what this module is for: the parameters get
declared once, checked against physical sense, echoed back in human terms,
and saved next to the results.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Annotated, Dict, List, Literal, Optional, Union

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

# g/mol. Extend as you add elements.
MOLAR_MASS = {
    "Li": 6.941, "Na": 22.990, "Mg": 24.305, "K": 39.098, "Ca": 40.078,
    "Rb": 85.468, "Cs": 132.905, "Sr": 87.62, "Ba": 137.327,
}


class ConfigError(Exception):
    """The declared parameters are missing, contradictory or unphysical."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --- sample roles -----------------------------------------------------
# A role says what a row is for. Each role carries the one extra fact that
# kind of row needs: a calibrant needs its nominal concentration, a sample
# needs its timepoint. Making these separate models means "a sample with no
# timepoint" is unrepresentable rather than a bug found three months later.

class CalibrationBlank(_Strict):
    role: Literal["calibration_blank"]


class Calibrant(_Strict):
    role: Literal["calibrant"]
    nominal_ppm: float = Field(gt=0, description="What this standard should read")


class Rinse(_Strict):
    role: Literal["rinse"]


class TimePoint(_Strict):
    role: Literal["baseline", "sample"]
    time_h: float = Field(ge=0, description="Elapsed experiment time in decimal hours")


class QCCheck(_Strict):
    role: Literal["qc_check"]
    expected_ppm: Dict[str, float] = Field(default_factory=dict)
    tolerance_pct: float = Field(default=10.0, gt=0)


class Unknown(_Strict):
    role: Literal["unknown"]


SampleRole = Annotated[
    Union[CalibrationBlank, Calibrant, Rinse, TimePoint, QCCheck, Unknown],
    Field(discriminator="role"),
]


# --- the rig ----------------------------------------------------------

class CellGeometry(_Strict):
    receiver_volume_ml: float = Field(gt=0)
    sample_draw_ml: float = Field(gt=0, description="Volume removed at each timepoint")
    membrane_area_cm2: float = Field(gt=0, description="Exposed area, not disc area")
    membrane_thickness_um: Optional[float] = Field(default=None, gt=0)
    temperature_c: Optional[float] = None

    @property
    def diameter_mm(self) -> float:
        """Circular-equivalent diameter. The sanity check you can picture."""
        return 2 * math.sqrt(self.membrane_area_cm2 / math.pi) * 10


class Policy(_Strict):
    below_loq: Literal["clip_zero", "flag", "propagate"] = "clip_zero"
    baseline_subtract: bool = True
    fit_window: Literal["auto", "all", "manual"] = "auto"
    fit_indices: Optional[List[int]] = None


class Feed(_Strict):
    """Donor side. Optional, but unlocks rejection and permeability."""
    composition_M: Dict[str, float] = Field(default_factory=dict)
    volume_ml: Optional[float] = Field(default=None, gt=0)


class RunConfig(_Strict):
    experiment_id: str
    raw_file: str
    cell: CellGeometry
    dilution_factor: float = Field(ge=1, description="1.0 means undiluted")
    samples: Dict[str, SampleRole]
    policy: Policy = Field(default_factory=Policy)
    feed: Optional[Feed] = None

    # --- derived ------------------------------------------------------

    @property
    def timepoints(self) -> List[tuple]:
        """(label, time_h) for baseline and samples, in time order."""
        pts = [(k, v.time_h) for k, v in self.samples.items() if isinstance(v, TimePoint)]
        return sorted(pts, key=lambda p: p[1])

    @property
    def baseline_label(self) -> str:
        for label, spec in self.samples.items():
            if isinstance(spec, TimePoint) and spec.role == "baseline":
                return label
        raise ConfigError("No baseline row")

    @property
    def volumes_ml(self) -> List[float]:
        """Receiver volume at each timepoint, shrinking by one draw each time."""
        v0, vs = self.cell.receiver_volume_ml, self.cell.sample_draw_ml
        return [v0 - i * vs for i in range(len(self.timepoints))]

    # --- validation ---------------------------------------------------

    @model_validator(mode="after")
    def _check(self) -> "RunConfig":
        pts = self.timepoints
        if not pts:
            raise ConfigError("No timepoints. Mark at least one row as baseline.")

        baselines = [k for k, v in self.samples.items()
                     if isinstance(v, TimePoint) and v.role == "baseline"]
        if len(baselines) != 1:
            raise ConfigError(
                f"Need exactly one baseline row, found {len(baselines)}: {baselines}. "
                "It is the subtrahend for every other point."
            )

        times = [t for _, t in pts]
        if len(set(times)) != len(times):
            raise ConfigError(f"Duplicate timepoints: {times}")

        if pts[0][0] != self.baseline_label:
            raise ConfigError(
                f"Baseline is {self.baseline_label!r} but the earliest timepoint "
                f"is {pts[0][0]!r} at {pts[0][1]} h."
            )

        final = self.volumes_ml[-1]
        if final <= 0:
            raise ConfigError(
                f"{len(pts)} draws of {self.cell.sample_draw_ml} mL empties a "
                f"{self.cell.receiver_volume_ml} mL cell (final volume {final} mL)."
            )

        for label, spec in self.samples.items():
            if isinstance(spec, QCCheck):
                unknown = set(spec.expected_ppm) - set(MOLAR_MASS)
                if unknown:
                    raise ConfigError(f"{label}: unknown elements {sorted(unknown)}")

        if self.policy.fit_window == "manual" and not self.policy.fit_indices:
            raise ConfigError("fit_window is 'manual' but fit_indices is empty")

        return self

    def warnings(self) -> List[str]:
        """Non-fatal things worth a human glance before computing."""
        out = []
        removed = self.cell.sample_draw_ml * len(self.timepoints)
        pct = 100 * removed / self.cell.receiver_volume_ml
        if pct > 10:
            out.append(f"Sampling removes {pct:.0f}% of the receiver volume.")
        if self.dilution_factor == 1:
            out.append("Dilution factor is 1. Confirm samples were run neat.")
        if self.cell.membrane_thickness_um is None:
            out.append("No membrane thickness: cannot report diffusivity or permeability.")
        if self.feed is None:
            out.append("No feed composition: cannot report rejection or permeability.")
        times = [t for _, t in self.timepoints]
        if len(times) > 2:
            gaps = [round(b - a, 4) for a, b in zip(times, times[1:])]
            if len(set(gaps)) > 1:
                out.append(f"Uneven sampling intervals (h): {gaps}")
        return out

    def describe(self) -> str:
        """The confirmation gate. Read this back before anything is computed."""
        c = self.cell
        lines = [
            f"Experiment      {self.experiment_id}",
            f"Raw file        {self.raw_file}",
            f"Receiver        {c.receiver_volume_ml} mL, "
            f"{c.sample_draw_ml} mL drawn per point "
            f"(final {self.volumes_ml[-1]:.1f} mL)",
            f"Membrane        {c.membrane_area_cm2} cm2 "
            f"(a {c.diameter_mm:.1f} mm circle)"
            + (f", {c.membrane_thickness_um} um thick" if c.membrane_thickness_um else ""),
            f"Dilution        {self.dilution_factor:g}x",
            f"Timepoints (h)  {[t for _, t in self.timepoints]}",
            f"Policy          below-LOQ {self.policy.below_loq}, "
            f"baseline subtract {self.policy.baseline_subtract}, "
            f"fit {self.policy.fit_window}",
        ]
        for w in self.warnings():
            lines.append(f"  ! {w}")
        return "\n".join(lines)


# --- io ---------------------------------------------------------------

def load_config(path: str | Path) -> RunConfig:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open() as fh:
        return RunConfig(**yaml.safe_load(fh))


def save_config(config: RunConfig, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as fh:
        yaml.safe_dump(config.model_dump(exclude_none=True), fh, sort_keys=False)
    return path


def check_against_run(config: RunConfig, labels: List[str]) -> List[str]:
    """Cross-check the config against the labels actually in the parsed file.

    Returns a list of problems. Empty means the two agree.
    """
    problems = []
    in_file, in_config = set(labels), set(config.samples)
    for label in sorted(in_file - in_config):
        problems.append(f"{label!r} is in the file but has no role.")
    for label in sorted(in_config - in_file):
        problems.append(f"{label!r} has a role but is not in the file.")
    for label, spec in config.samples.items():
        if isinstance(spec, Unknown):
            problems.append(f"{label!r} is still marked unknown.")
    return problems


if __name__ == "__main__":
    import sys

    cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else "runs/example.yaml")
    print(cfg.describe())