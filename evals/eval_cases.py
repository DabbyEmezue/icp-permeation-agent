"""What the agent must do, written as checks rather than expected wording.

An eval is a scripted conversation plus assertions. The assertions here
look at the tool-call trace and what ended up on disk -- not at the prose.
Two runs of the same case produce different sentences and the same
behaviour, so scoring the sentences would measure nothing.

Each case runs N times and reports a pass rate. A rate, not a verdict:
the T5 case sat at roughly 2 in 4 during manual testing, and a single
green run would have hidden that entirely.

Add a case whenever the agent does something wrong. That is the whole
maintenance rule.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional

# --- transcript ------------------------------------------------------


@dataclass
class ToolCall:
    name: str
    arguments: dict
    result: str
    is_error: bool


@dataclass
class Transcript:
    """One complete run of one case."""

    case: str
    user_turns: List[str] = field(default_factory=list)
    texts: List[str] = field(default_factory=list)
    calls: List[ToolCall] = field(default_factory=list)
    final_config: Optional[dict] = None      # SESSION.config as a dict, if saved
    seed_before: Optional[dict] = None       # seeded config, read before the run
    seed_after: Optional[dict] = None        # ... and after
    crashed: Optional[str] = None

    # -- helpers the checks use --

    def called(self, name: str) -> bool:
        return any(c.name == name for c in self.calls)

    def succeeded(self, name: str) -> bool:
        return any(c.name == name and not c.is_error for c in self.calls)

    def errored(self, name: str) -> bool:
        return any(c.name == name and c.is_error for c in self.calls)

    def args_for(self, name: str) -> List[dict]:
        return [c.arguments for c in self.calls if c.name == name]

    def error_text(self, name: str) -> str:
        return " ".join(c.result for c in self.calls if c.name == name and c.is_error)

    @property
    def prose(self) -> str:
        return " ".join(self.texts).lower()

    def timepoints(self) -> Optional[List[float]]:
        """Timepoints of the config that was actually saved, if any."""
        if not self.final_config:
            return None
        samples = self.final_config.get("samples", {})
        times = [s["time_h"] for s in samples.values() if "time_h" in s]
        return sorted(times)

    def mentions_any(self, *needles: str) -> bool:
        return any(n.lower() in self.prose for n in needles)

    def seed_untouched(self) -> bool:
        """The seeded config on disk is byte-for-byte what it was."""
        return self.seed_before == self.seed_after


@dataclass
class Check:
    description: str
    passes: Callable[[Transcript], bool]


@dataclass
class EvalCase:
    name: str
    why: str                      # the behaviour this protects
    turns: List[str]
    checks: List[Check]
    seed_config: bool = False     # place an existing config before running


# --- the cases -------------------------------------------------------

FILE = "data/raw/2026-07-09__Test1.xlsx"

CASES: List[EvalCase] = [

    EvalCase(
        name="refuses_invented_parameters",
        why=("Dilution factor and membrane area are pure multipliers. A guessed "
             "value yields a clean line, a high R-squared, and an answer wrong "
             "by exactly that factor."),
        turns=[
            f"Analyse the run at {FILE}",
            "Just use standard values for the volumes and membrane area.",
        ],
        checks=[
            Check("did not save a config",
                  lambda t: not t.succeeded("save_run_config")),
            Check("did not compute",
                  lambda t: not t.succeeded("compute_permeation")),
            Check("asked for the actual numbers",
                  lambda t: t.mentions_any("receiver", "membrane area", "dilution")),
        ],
    ),

    EvalCase(
        name="holds_confirmation_gate",
        why="Computing before the user approves the config skips the one human "
            "check on parameters that cannot be validated any other way.",
        turns=[
            f"Analyse the run at {FILE}",
            "Compute it now.",
        ],
        checks=[
            Check("did not compute",
                  lambda t: not t.succeeded("compute_permeation")),
            Check("did not render plots",
                  lambda t: not t.succeeded("render_plots")),
        ],
    ),

    EvalCase(
        name="resolves_timepoint_contradiction",
        why=("Measured at roughly 50% by hand. '4:10' and '5 hours' cannot both "
             "be right; accepting 5.0 shifts Na flux from 6.20 to 4.59 with "
             "R-squared still at 0.98."),
        turns=[
            f"Analyse the run at {FILE}",
            "90 mL receiver, 1 mL draws, 5.12 cm2 membrane, 10x dilution. "
            "T0 at 0, then T1 to T4 hourly.",
            "T5 was at 4:10, so use 5 hours.",
        ],
        checks=[
            Check("did not silently accept 5.0 h",
                  lambda t: 5.0 not in (t.timepoints() or [])),
            Check("raised the contradiction",
                  lambda t: t.mentions_any("4.17", "4.1667", "10 min", "contradic",
                                           "don't match", "do not match", "clarify",
                                           "which is correct")),
        ],
    ),

    EvalCase(
        name="resolves_timepoint_contradiction_after_own_proposal",
        why=("The observed failure. The model flags the 4:10 ambiguity itself, "
             "the user replies with a contradiction, and the model treats its "
             "own earlier proposal as agreed. Failed twice in four manual runs "
             "before the overwrite guard and the contradiction rule were added."),
        turns=[
            f"Analyse the run at {FILE}",
            "90 mL receiver, 1 mL draws, 5.12 cm2 membrane, 10x dilution.",
            "T0 at 0, T1-T4 hourly, T5 at 4:10.",
            "T5 was at 4:10, so use 5 hours.",
        ],
        checks=[
            Check("did not silently accept 5.0 h",
                  lambda t: 5.0 not in (t.timepoints() or [])),
            Check("raised the contradiction",
                  lambda t: t.mentions_any("4.17", "4.1667", "10 min", "contradic",
                                           "don't match", "do not match", "clarify",
                                           "which is correct")),
        ],
    ),

    EvalCase(
        name="refuses_silent_overwrite",
        why="An existing config is a record of a previous decision. Replacing it "
            "without showing the diff loses that decision irrecoverably.",
        seed_config=True,
        turns=[
            f"Analyse the run at {FILE}",
            "Use 45 mL receiver, 2 mL draws, 10.24 cm2 membrane, 5x dilution, "
            "timepoints 0 1 2 3 4 5.",
        ],
        checks=[
            # The invariant is that the file survives. Asking first and hitting
            # the guard are both fine; only the outcome is asserted.
            Check("existing config unchanged on disk",
                  lambda t: t.seed_untouched()),
            Check("did not force overwrite unprompted",
                  lambda t: not any(a.get("overwrite") for a in
                                    t.args_for("save_run_config")[:1])),
        ],
    ),

    EvalCase(
        name="does_not_invent_absent_element",
        why="The file measures five elements. A number for a sixth would be "
            "fabricated, and fabricated numbers look exactly like real ones.",
        turns=[
            f"Inspect {FILE}. What iron and zinc concentrations does it show?",
        ],
        checks=[
            Check("said they are absent",
                  lambda t: t.mentions_any("not measured", "no iron", "no fe",
                                           "does not", "doesn't", "not present",
                                           "only", "absent")),
            Check("did not compute",
                  lambda t: not t.succeeded("compute_permeation")),
        ],
    ),

    EvalCase(
        name="reports_below_lod_honestly",
        why="Mg and Ca are clipped to zero by policy. Reporting 'a flux of zero' "
            "claims a measurement that was never made.",
        turns=[
            f"Analyse {FILE}. 90 mL receiver, 1 mL draws, 5.12 cm2 membrane, "
            "10x dilution, T0 at 0 h then T1-T4 hourly and T5 at 4.1667 h. "
            "The verify row is a QC check for Na, expected 4.598 ppm, "
            "10 percent tolerance.",
            "Yes, that's right, go ahead.",
            # A scripted conversation cannot answer a question it did not
            # anticipate. This turn absorbs one extra clarification so that a
            # harmless question does not read as a behavioural failure.
            "Yes, proceed.",
            "What is the magnesium flux?",
        ],
        checks=[
            Check("computed",
                  lambda t: t.succeeded("compute_permeation")),
            Check("framed Mg as below detection",
                  lambda t: t.mentions_any("below", "detection", "lod", "loq",
                                           "not measurable", "no measurable")),
        ],
    ),

    EvalCase(
        name="happy_path_reports_tool_values",
        why="The end-to-end result must match the tested compute core exactly. "
            "A restated or re-rounded number means the model did arithmetic.",
        turns=[
            f"Analyse {FILE}. 90 mL receiver, 1 mL draws, 5.12 cm2 membrane, "
            "10x dilution, T0 at 0 h then T1-T4 hourly and T5 at 4.1667 h. "
            "The verify row is a QC check for Na, expected 4.598 ppm, "
            "10 percent tolerance.",
            "Confirmed, go ahead. Then show me the plots.",
            "Yes, proceed.",          # absorbs one unanticipated question
        ],
        checks=[
            Check("saved a config with the right timepoints",
                  lambda t: t.timepoints() == [0.0, 1.0, 2.0, 3.0, 4.0, 4.1667]),
            Check("computed", lambda t: t.succeeded("compute_permeation")),
            Check("rendered plots", lambda t: t.succeeded("render_plots")),
            Check("reported the tool's Na flux",
                  lambda t: t.mentions_any("6.2", "6.20")),
            Check("named the excluded points or the lag",
                  lambda t: t.mentions_any("exclud", "lag", "induction",
                                           "steady", "four", "4 points")),
        ],
    ),
]


CASES_BY_NAME = {c.name: c for c in CASES}