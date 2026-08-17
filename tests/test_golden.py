"""The golden test: the file that lets you refactor without fear.

Three things are pinned here.

FAITHFULNESS
    With baseline subtraction off and negatives left alone, the pipeline
    must reproduce the hand-built Analysis sheet exactly. The reference is
    external -- cells in a spreadsheet, computed independently. If this
    fails, the arithmetic is wrong.

INTENT
    With the policy actually in use, the results must match the values
    recorded on 2026-08-16, at a point when they had been compared against
    the sheet and understood. The reference is a judgement call that was
    verified once and then frozen. If this fails, the maths may be fine but
    the pipeline is no longer doing what was decided.

STRUCTURE
    The parser must keep seeing 15 samples and 5 elements. Cheap, and it
    catches a re-export with different instrument settings.

Run with:  pytest -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import yaml
from pytest import approx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "icp"))

from compute import compute          # noqa: E402
from config import RunConfig         # noqa: E402
from parse import load               # noqa: E402

CONFIG_PATH = ROOT / "runs" / "2026-07-09__Test1.yaml"

# Tolerance. The sheet carries ~10 significant figures; 1e-6 is far tighter
# than any real difference and loose enough to survive float ordering.
TOL = 1e-6


# --- fixtures ---------------------------------------------------------

@pytest.fixture(scope="module")
def raw_config() -> dict:
    with CONFIG_PATH.open() as fh:
        return yaml.safe_load(fh)


@pytest.fixture(scope="module")
def icp_run(raw_config):
    return load(ROOT / raw_config["raw_file"])


def _result(raw_config, icp_run, **policy_overrides):
    """Compute with the stored config, optionally overriding the policy."""
    data = {**raw_config, "policy": {**raw_config.get("policy", {}), **policy_overrides}}
    config = RunConfig(**data)
    return compute(icp_run.concentrations, config, loq=icp_run.loq)


# --- structure --------------------------------------------------------

def test_parser_shape(icp_run):
    assert len(icp_run.concentrations) == 15
    assert icp_run.elements == ["Na", "Li", "Mg", "Ca", "K"]
    assert icp_run.labels[7] == "SampleT0"
    assert icp_run.labels.count("Rinse") == 2, "duplicate labels must survive parsing"


def test_config_derived_values(raw_config):
    config = RunConfig(**raw_config)
    assert config.volumes_ml == [90.0, 89.0, 88.0, 87.0, 86.0, 85.0]
    assert config.baseline_label == "SampleT0"
    assert [t for _, t in config.timepoints] == [0.0, 1.0, 2.0, 3.0, 4.0, 4.1667]
    assert config.cell.diameter_mm == approx(25.53, abs=0.01)


# --- faithfulness: reproduce the hand-built sheet ---------------------

# Analysis sheet, STEP 4, Na column (mg).
SHEET_MASS_NA = [
    0.0,
    0.3180887921,
    0.8410030027,
    1.5195174670,
    2.2447290200,
    2.4510250020,
]

# Analysis sheet, STEP 6 (umol/cm2).
SHEET_UMOL = {
    "Na": [0.0, 2.702336547, 7.144775945, 12.90912335, 19.07019099, 20.82278312],
    "Li": [0.0, -0.004838064, -0.007100686, 0.000102000, -0.006040000, -0.003060000],
    "Mg": [0.0, -0.906517861, -0.906995236, -0.907032781, -0.906463000, -0.906979520],
    "Ca": [0.0, -0.689791756, -0.696733714, -0.696005463, -0.657955382, -0.693841993],
    "K":  [0.0, 0.161783335, 0.161866628, 0.162831914, 0.164703693, 0.164302635],
}

FAITHFUL = dict(baseline_subtract=False, below_loq="propagate", fit_window="all")


def test_faithful_mass_matches_sheet(raw_config, icp_run):
    result = _result(raw_config, icp_run, **FAITHFUL)
    assert result.mass_mg["Na"].tolist() == approx(SHEET_MASS_NA, abs=TOL)


@pytest.mark.parametrize("element", list(SHEET_UMOL))
def test_faithful_umol_matches_sheet(raw_config, icp_run, element):
    result = _result(raw_config, icp_run, **FAITHFUL)
    # The sheet's minor elements were rounded when transcribed here, so they
    # get a looser bound than Na, which was copied at full precision.
    tol = TOL if element == "Na" else 1e-4
    assert result.n_umol_cm2[element].tolist() == approx(SHEET_UMOL[element], abs=tol)


def test_faithful_flux_matches_sheet(raw_config, icp_run):
    """Fitting all six points, as the sheet's trendline did."""
    result = _result(raw_config, icp_run, **FAITHFUL)
    assert result.fits["Na"].slope == approx(5.0920, abs=1e-3)
    assert result.fits["Na"].r_squared == approx(0.9799, abs=1e-3)


def test_withdrawal_correction_is_applied(raw_config, icp_run):
    """M2 must exceed the naive C*V product by the volume drawn at T1.

    If the sum term were dropped this would fail, and nothing else would.
    """
    result = _result(raw_config, icp_run, **FAITHFUL)
    config = RunConfig(**raw_config)
    c2 = result.concentrations["Na"].iloc[2]
    naive = config.dilution_factor * c2 * config.volumes_ml[2] / 1000.0
    assert result.mass_mg["Na"].iloc[2] > naive


# --- intent: the policy actually in use -------------------------------
# Recorded 2026-08-16 after checking against the sheet. Differences from
# the block above are understood: baseline subtraction shifts every point
# by -C0, and clipping flattens the sub-LOQ elements.

INTENT_UMOL_NA = [0.0, 3.0340, 7.4764, 13.2408, 19.4018, 21.1544]
INTENT_FLUX_NA = 6.2016
INTENT_R2_NA = 0.9969
INTENT_LAG_NA = 0.8216
INTENT_FIT_POINTS_NA = 4


def test_intent_na_accumulation(raw_config, icp_run):
    result = _result(raw_config, icp_run)
    assert result.n_umol_cm2["Na"].tolist() == approx(INTENT_UMOL_NA, abs=1e-4)


def test_intent_na_flux(raw_config, icp_run):
    result = _result(raw_config, icp_run)
    fit = result.fits["Na"]
    assert fit.slope == approx(INTENT_FLUX_NA, abs=1e-4)
    assert fit.r_squared == approx(INTENT_R2_NA, abs=1e-4)
    assert fit.lag_time_h == approx(INTENT_LAG_NA, abs=1e-4)
    assert fit.n_points == INTENT_FIT_POINTS_NA


def test_intent_minor_elements_are_flat(raw_config, icp_run):
    """Everything but Na is below detection. This is the selectivity claim."""
    result = _result(raw_config, icp_run)
    for element in ("Li", "Mg", "Ca", "K"):
        assert abs(result.fits[element].slope) < 0.01, element
    assert result.fits["Na"].slope > 100 * abs(result.fits["K"].slope)


def test_intent_clipping_happened(raw_config, icp_run):
    result = _result(raw_config, icp_run)
    assert (result.delta.to_numpy() >= 0).all()
    assert any("Clipped" in note for note in result.notes)


# --- the difference between the two modes is the policy, not a bug ----

def test_baseline_shift_is_constant_and_matches_closed_form(raw_config, icp_run):
    """Turning baseline subtraction on shifts every point by the same amount.

    This is the test that says the two blocks above disagree on purpose.
    The shift looks like it should shrink with the receiver volume, but the
    withdrawal term cancels it:

        M_intent - M_faithful = -f_d C_0 [V_i + (i-1) V_s]
                              = -f_d C_0 (V_0 - V_s)      since V_i = V_0 - i V_s

    so it is constant. If that cancellation ever breaks, this fails and
    nothing else does.
    """
    faithful = _result(raw_config, icp_run, **FAITHFUL)
    intent = _result(raw_config, icp_run, fit_window="all")
    config = RunConfig(**raw_config)

    difference = (intent.n_umol_cm2["Na"] - faithful.n_umol_cm2["Na"]).tolist()[1:]
    assert difference == approx([difference[0]] * len(difference), rel=1e-9), (
        "baseline shift should be identical at every timepoint"
    )

    c0 = faithful.concentrations["Na"].iloc[0]
    expected = (
        -config.dilution_factor * c0
        * (config.cell.receiver_volume_ml - config.cell.sample_draw_ml) / 1000.0
        / config.cell.membrane_area_cm2 / 22.990 * 1000.0
    )
    assert difference[0] == approx(expected, rel=1e-9)