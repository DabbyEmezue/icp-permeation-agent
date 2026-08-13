"""Read raw ICP-OES export files into tidy tables.

The instrument writes a wide table with a four-row header:

    row 0   block name        e.g. "MeasuredConcentration.Average"
    row 1   replicate index   0, 1, 2 (or 0 for averaged blocks)
    row 2   element line      e.g. "Na 588.995 (Aqueous-Axial-iFR)"
    row 3   unit              e.g. "Y (ppm)"

Data starts at row 4. Column 0 is the run number, column 1 the sample
label. Everything else belongs to one of ~38 named blocks.

This module knows nothing about permeation, volumes or membranes. It
only answers: what did the instrument measure, and how much should we
trust it?
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

HEADER_ROWS = 4
RUN_COL = 0
LABEL_COL = 1

# Block names we pull out. Everything else is ignored.
CONCENTRATION = "MeasuredConcentration.Average"
LOD = "ExtCal.LOD"
LOQ = "ExtCal.MQL"
CAL_R2 = "ExtCal.CoefficientOfDetermination"
RSD = "Raw.RSD"
START_TIME = "StartTime"

_ELEMENT_LINE = re.compile(r"^\s*([A-Z][a-z]?)\s+([\d.]+)")


class ParseError(Exception):
    """The file is not shaped like an ICP-OES export."""


@dataclass
class IcpRun:
    """Everything one instrument file has to say.

    concentrations : one row per sample in run order, columns
        ``run``, ``sample``, then one column per element in ppm.
    wavelengths : element symbol -> emission line, e.g. {"Na": "588.995"}
    lod, loq, calibration_r2 : one value per element
    rsd : per-sample relative standard deviation, same shape as
        ``concentrations``. Replicate precision, in percent.
    timestamps : when each sample was aspirated
    """

    concentrations: pd.DataFrame
    wavelengths: dict[str, str]
    lod: pd.Series
    loq: pd.Series
    calibration_r2: pd.Series
    rsd: pd.DataFrame
    timestamps: pd.Series
    source: Path

    @property
    def elements(self) -> list[str]:
        return [c for c in self.concentrations.columns if c not in ("run", "sample")]

    @property
    def labels(self) -> list[str]:
        return self.concentrations["sample"].tolist()

    def __repr__(self) -> str:
        return (
            f"IcpRun({self.source.name}: {len(self.concentrations)} samples, "
            f"elements={self.elements})"
        )


def _read_raw(path: Path, sheet: str | int | None) -> pd.DataFrame:
    """Load the file with no header interpretation at all."""
    if path.suffix.lower() in (".xlsx", ".xlsm", ".xls"):
        return pd.read_excel(path, sheet_name=0 if sheet is None else sheet, header=None)
    return pd.read_csv(path, header=None)


def _block_columns(raw: pd.DataFrame, block: str) -> list[int]:
    """Column indices belonging to a named header block."""
    row = raw.iloc[0]
    return [c for c in range(raw.shape[1]) if str(row[c]).strip() == block]


def _element_symbol(line_label: str) -> str:
    """'Na 588.995 (Aqueous-Axial-iFR)' -> 'Na'."""
    match = _ELEMENT_LINE.match(str(line_label))
    if not match:
        raise ParseError(f"Cannot read an element symbol from {line_label!r}")
    return match.group(1)


def _wavelength(line_label: str) -> str:
    match = _ELEMENT_LINE.match(str(line_label))
    return match.group(2) if match else ""


def _block_frame(raw: pd.DataFrame, block: str) -> pd.DataFrame:
    """Extract one block as a frame indexed by run order, columns = elements."""
    cols = _block_columns(raw, block)
    if not cols:
        raise ParseError(f"No {block!r} block in this file")
    frame = raw.iloc[HEADER_ROWS:, cols].apply(pd.to_numeric, errors="coerce")
    frame.columns = [_element_symbol(raw.iat[2, c]) for c in cols]
    return frame.reset_index(drop=True)


def _per_element_series(raw: pd.DataFrame, block: str) -> pd.Series:
    """Blocks that repeat one value down every row (LOD, LOQ, calibration R2)."""
    frame = _block_frame(raw, block)
    return frame.iloc[0]


def load(path: str | Path, sheet: str | int | None = None) -> IcpRun:
    """Read an ICP-OES export.

    Parameters
    ----------
    path : .xlsx or .csv straight from the instrument.
    sheet : sheet name or index for workbooks. Defaults to the first sheet.

    Raises
    ------
    ParseError : if the expected header structure or blocks are missing.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)

    raw = _read_raw(path, sheet)
    if raw.shape[0] <= HEADER_ROWS:
        raise ParseError(f"{path.name} has no data rows below the header")

    conc = _block_frame(raw, CONCENTRATION)
    elements = list(conc.columns)

    meta = raw.iloc[HEADER_ROWS:, [RUN_COL, LABEL_COL]].reset_index(drop=True)
    meta.columns = ["run", "sample"]
    meta["sample"] = meta["sample"].astype(str).str.strip()
    concentrations = pd.concat([meta, conc], axis=1)

    wavelengths = {
        _element_symbol(raw.iat[2, c]): _wavelength(raw.iat[2, c])
        for c in _block_columns(raw, CONCENTRATION)
    }

    # Optional diagnostics: absent in trimmed exports, so degrade gracefully.
    def optional(block: str, per_element: bool = True):
        try:
            return _per_element_series(raw, block) if per_element else _block_frame(raw, block)
        except ParseError:
            return pd.Series(dtype=float, index=elements) if per_element else pd.DataFrame()

    timestamps = pd.Series(dtype="datetime64[ns]")
    time_cols = _block_columns(raw, START_TIME)
    if time_cols:
        timestamps = pd.to_datetime(
            raw.iloc[HEADER_ROWS:, time_cols[0]], errors="coerce"
        ).reset_index(drop=True)

    return IcpRun(
        concentrations=concentrations,
        wavelengths=wavelengths,
        lod=optional(LOD),
        loq=optional(LOQ),
        calibration_r2=optional(CAL_R2),
        rsd=optional(RSD, per_element=False),
        timestamps=timestamps,
        source=path,
    )


if __name__ == "__main__":
    import sys

    run = load(sys.argv[1] if len(sys.argv) > 1 else "data/raw/ICP_Analysis_Sheet.xlsx")
    print(run)
    print()
    print(run.concentrations.to_string(index=False))
    print()
    print("wavelengths      ", run.wavelengths)
    print("calibration R2   ", run.calibration_r2.round(5).to_dict())
    print("instrument LOD   ", run.lod.to_dict())