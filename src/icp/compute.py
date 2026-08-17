"""Permeation and flux from measured concentrations.

One function in, one table out. No printing, no plotting, no asking. That
purity is what makes it testable in isolation, and being testable in
isolation is what makes the agent safe to point at it.

The chain, for each element:

    1. baseline subtract   dC_i = C_i - C_0        (below-LOQ policy applied)
    2. cumulative mass     M_i = f_d (dC_i V_i + V_s sum_{j<i} dC_j)
    3. per unit area       Q_i = M_i / A
    4. molar               n_i = Q_i / M_w * 1e6   [umol/cm2]
    5. flux                J   = dn/dt from a linear fit

Step 2 accounts for the fact that each draw physically removes analyte
from the receiver. Without the sum term the accumulated mass is
underestimated, and increasingly so at later timepoints.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from config import MOLAR_MASS, RunConfig, TimePoint


class ComputeError(Exception):
    """The data and the config cannot be reconciled."""


@dataclass
class FluxFit:
    """A straight line through the accumulation curve."""

    element: str
    slope: float           # umol/cm2/h  -- the flux
    intercept: float       # umol/cm2
    r_squared: float
    lag_time_h: float      # -intercept/slope; negative means no induction period
    n_points: int
    indices: List[int]     # which timepoints were used
    diffusivity_cm2_s: Optional[float] = None

    def __repr__(self) -> str:
        return (f"FluxFit({self.element}: J={self.slope:.4g} umol/cm2/h, "
                f"R2={self.r_squared:.4f}, n={self.n_points})")


@dataclass
class PermeationResult:
    """Everything the maths produced, plus enough provenance to defend it."""

    times_h: np.ndarray
    labels: List[str]
    concentrations: pd.DataFrame   # as measured, ppm
    delta: pd.DataFrame            # baseline-subtracted, policy applied
    mass_mg: pd.DataFrame          # cumulative, corrected for withdrawal
    q_mg_cm2: pd.DataFrame
    n_umol_cm2: pd.DataFrame
    fits: Dict[str, FluxFit]
    volumes_ml: List[float]
    config: RunConfig
    notes: List[str] = field(default_factory=list)

    @property
    def flux_table(self) -> pd.DataFrame:
        return pd.DataFrame(
            [{"element": f.element, "J_umol_cm2_h": f.slope, "R2": f.r_squared,
              "lag_h": f.lag_time_h, "n_points": f.n_points}
             for f in self.fits.values()]
        ).set_index("element")

    def selectivity(self, a: str, b: str) -> float:
        """Flux ratio. Meaningless if the denominator is near zero."""
        return self.fits[a].slope / self.fits[b].slope


def _ordered_samples(concentrations: pd.DataFrame, config: RunConfig):
    """Pull the timepoint rows out in time order, matched to the config."""
    rows, times, labels = [], [], []
    for label, time_h in config.timepoints:
        match = concentrations.index[concentrations["sample"] == label].tolist()
        if not match:
            raise ComputeError(f"{label!r} is in the config but not in the data")
        if len(match) > 1:
            raise ComputeError(
                f"{label!r} appears {len(match)} times in the data; "
                "timepoint labels must be unique"
            )
        rows.append(match[0])
        times.append(time_h)
        labels.append(label)
    return rows, np.asarray(times, dtype=float), labels


def _apply_baseline(values: np.ndarray, config: RunConfig, loq: pd.Series,
                    elements: List[str], notes: List[str]) -> np.ndarray:
    """Baseline subtraction and the below-LOQ policy."""
    out = values - values[0] if config.policy.baseline_subtract else values.copy()

    policy = config.policy.below_loq
    if policy == "clip_zero":
        n_clipped = int((out < 0).sum())
        if n_clipped:
            notes.append(f"Clipped {n_clipped} negative value(s) to zero.")
        out = np.clip(out, 0.0, None)
    elif policy == "flag":
        for j, element in enumerate(elements):
            threshold = loq.get(element, np.nan)
            if np.isfinite(threshold) and (out[1:, j] < threshold).any():
                notes.append(f"{element}: values below LOQ ({threshold:.4g} ppm) retained.")
    return out


def _cumulative_mass(delta: np.ndarray, config: RunConfig) -> np.ndarray:
    """M_i = f_d (dC_i V_i + V_s sum_{j<i} dC_j), in mg.

    ppm is mg/L, so volumes go in litres. The sum term restores analyte
    that left the cell in earlier draws.
    """
    volumes_l = np.asarray(config.volumes_ml, dtype=float) / 1000.0
    draw_l = config.cell.sample_draw_ml / 1000.0
    f_d = config.dilution_factor

    mass = np.zeros_like(delta)
    for i in range(1, len(delta)):
        withdrawn = delta[1:i].sum(axis=0) if i > 1 else 0.0
        mass[i] = f_d * (delta[i] * volumes_l[i] + draw_l * withdrawn)
    return mass


def _fit(times: np.ndarray, n: np.ndarray, indices: List[int], element: str,
         thickness_um: Optional[float]) -> FluxFit:
    t, y = times[indices], n[indices]
    slope, intercept = np.polyfit(t, y, 1)

    predicted = slope * t + intercept
    ss_res = float(((y - predicted) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    lag = -intercept / slope if slope != 0 else float("nan")

    diffusivity = None
    if thickness_um and lag > 0:
        # D = L^2 / (6 t_lag), the classic time-lag result. cm and seconds.
        length_cm = thickness_um * 1e-4
        diffusivity = length_cm ** 2 / (6 * lag * 3600)

    return FluxFit(element=element, slope=float(slope), intercept=float(intercept),
                   r_squared=r_squared, lag_time_h=float(lag),
                   n_points=len(indices), indices=list(indices),
                   diffusivity_cm2_s=diffusivity)


def _auto_window(times: np.ndarray, y: np.ndarray) -> List[int]:
    """Widest trailing window with at least three points and the best R2.

    Steady state is at the end of the curve, so windows are anchored to the
    last point and grown backwards. Ties go to the longer window: more
    points is a more honest fit than a marginally better R2 on fewer.
    """
    best, best_r2 = list(range(len(times))), -np.inf
    for start in range(0, len(times) - 2):
        idx = list(range(start, len(times)))
        slope, intercept = np.polyfit(times[idx], y[idx], 1)
        residual = y[idx] - (slope * times[idx] + intercept)
        total = y[idx] - y[idx].mean()
        ss_tot = float((total ** 2).sum())
        if ss_tot == 0:
            continue
        r2 = 1.0 - float((residual ** 2).sum()) / ss_tot
        if r2 > best_r2 + 1e-6:
            best_r2, best = r2, idx
    return best


def compute(concentrations: pd.DataFrame, config: RunConfig,
            loq: Optional[pd.Series] = None) -> PermeationResult:
    """Run the full chain.

    Parameters
    ----------
    concentrations : the ``IcpRun.concentrations`` frame from parse.load
    config : validated RunConfig
    loq : optional per-element quantitation limits, used by the 'flag' policy
    """
    elements = [c for c in concentrations.columns if c not in ("run", "sample")]
    if not elements:
        raise ComputeError("No element columns in the data")

    missing = [e for e in elements if e not in MOLAR_MASS]
    if missing:
        raise ComputeError(f"No molar mass for {missing}. Add them to MOLAR_MASS.")

    rows, times, labels = _ordered_samples(concentrations, config)
    values = concentrations.loc[rows, elements].to_numpy(dtype=float)

    notes: List[str] = []
    loq = pd.Series(dtype=float) if loq is None else loq
    delta = _apply_baseline(values, config, loq, elements, notes)

    mass = _cumulative_mass(delta, config)
    q = mass / config.cell.membrane_area_cm2
    molar_mass = np.array([MOLAR_MASS[e] for e in elements])
    n = q / molar_mass * 1000.0     # mg/cm2 / (g/mol) -> umol/cm2

    fits = {}
    for j, element in enumerate(elements):
        if config.policy.fit_window == "manual":
            indices = config.policy.fit_indices
        elif config.policy.fit_window == "all":
            indices = list(range(len(times)))
        else:
            indices = _auto_window(times, n[:, j])
        fits[element] = _fit(times, n[:, j], indices, element,
                             config.cell.membrane_thickness_um)
        if fits[element].slope <= 0:
            notes.append(f"{element}: flux is not positive; no measurable permeation.")

    frame = lambda a: pd.DataFrame(a, index=times, columns=elements)
    return PermeationResult(
        times_h=times, labels=labels,
        concentrations=frame(values), delta=frame(delta),
        mass_mg=frame(mass), q_mg_cm2=frame(q), n_umol_cm2=frame(n),
        fits=fits, volumes_ml=config.volumes_ml, config=config, notes=notes,
    )


if __name__ == "__main__":
    import sys
    from parse import load
    from config import load_config

    cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else "runs/example.yaml")
    run = load(cfg.raw_file)
    result = compute(run.concentrations, cfg, loq=run.loq)

    print("Accumulated permeation, umol/cm2")
    print(result.n_umol_cm2.round(4).to_string())
    print()
    print("Flux")
    print(result.flux_table.round(4).to_string())
    for note in result.notes:
        print(f"  ! {note}")