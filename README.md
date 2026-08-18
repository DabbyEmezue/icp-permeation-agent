# ICP permeation agent

Turns a raw ICP-OES export into validated cation flux and permeation
results. An LLM handles the conversation — reading sample labels, asking
for the parameters the file cannot contain, interpreting the outcome. Every
number comes from tested Python.

```
python3 src/icp/agent.py

> Analyse the run from 9 July

  [list_raw_files] [inspect_workbook]

  Six calibration standards (WS0 blank, WS5–WS1 spanning 0.01–10 ppm),
  two rinse blanks, SampleT0 as baseline, T1–T5 as timepoints, and a
  verification standard. I need six things that aren't in the file:
  receiver volume, draw volume per timepoint, membrane area, dilution
  factor, elapsed hours for each timepoint, and the expected value for
  the verify row.
```

Result on the reference dataset: **Na flux 6.20 µmol·cm⁻²·h⁻¹** (R² 0.997,
lag 0.82 h, four points fitted). Li, Mg, Ca and K below the working
detection limit.

---

## Why it is built this way

A dilution factor and a membrane area are pure multipliers on the final
flux. Enter 100 instead of 10 and every result is ten times too large —
with a straight line, an R² of 0.997, and nothing anywhere in the output
that looks wrong. Fit quality is completely blind to it.

That failure mode drives the whole design. **The model orchestrates; it
never calculates.** It chooses tools, maps labels, asks questions and
writes the discussion. Arithmetic happens in code with a regression suite
behind it.

```
raw export ──▶ parse ──▶ [ elicitation ] ──▶ validated config
                                                    │
                                                    ▼
                                            QC gate ──▶ compute ──▶ fit
                                                    │
                                                    ▼
                                        [ interpretation ] ──▶ outputs
```

Square brackets are the model. Everything between them is deterministic.

## What is measured, and how

For each element, with `f_d` the dilution factor, `V_i` the receiver volume
at timepoint `i`, and `V_s` the volume drawn each time:

```
ΔC_i = max(C_i − C_0, 0)                          baseline, below-LOQ policy
M_i  = f_d (ΔC_i V_i + V_s Σ_{j<i} ΔC_j)          cumulative mass, mg
n_i  = M_i / (A · M_w) × 10⁶                      µmol·cm⁻²
J    = dn/dt over the steady-state window          µmol·cm⁻²·h⁻¹
```

The `V_s Σ` term restores analyte physically removed by earlier sampling.
Without it the accumulated mass is underestimated, increasingly so at later
timepoints. One test asserts it specifically, because every other test
still passes if it is dropped — the numbers just come out slightly smaller
and entirely plausible.

## Detection limits

The instrument reports an LOD of 0.00075 ppm for Na. The working limit,
derived from how far the calibration standards actually fell from the
fitted line, is **0.073 ppm** — about a hundred times higher. The 0.1 ppm
standard read 0.042; the 1.0 ppm standard read 1.16.

The pipeline uses the derived limit, not the instrument's. Only the low
decade of the curve enters the estimate: absolute residuals scale with
concentration, so including a 10 ppm point inflates the result by an order
of magnitude and produces a limit above the samples themselves.

This is why Mg and Ca are reported as *below detection* rather than as a
flux of zero. Clipping a sub-limit value to zero is an arithmetic
convenience, not a measurement.

## Quality gate

Five checks, each returning `pass`, `warn`, `fail` or `not_assessed`. A
failure blocks computation; proceeding requires an explicit acknowledgement
that is then recorded in the report.

| Check | On the reference run |
|---|---|
| Calibration R² | `warn` — Ca 0.99778, below the 0.999 threshold |
| Working limits | `pass` — Na 0.0727 ppm |
| Check-standard recovery | `not_assessed` — no verification standard declared |
| Rinse carryover | `pass` — highest rinse 0.20 × LOQ |
| Replicate precision | `pass` — worst 2.1 % RSD |

`not_assessed` is a distinct outcome on purpose. A run whose recovery check
passed and a run that had no check standard are different claims, and the
report says which one it is.

## Testing

**Golden tests (15).** Two references. *Faithfulness* reproduces a
hand-built spreadsheet exactly — `M₁ = 0.3180887921` to ten decimal places
— proving the arithmetic. *Intent* pins the policy decisions (baseline
subtraction, sub-limit clipping, fit window) to values verified once and
then frozen.

They have already earned their place. The agent once wrote a wrong
timepoint into a config; `pytest` caught it in 0.44 s and showed the
consequence: Na flux 4.59 instead of 6.20, **a 26 % error, with R² still at
0.983**.

**Behavioural evals (8 cases).** Scripted conversations run N times each
against the real agent in a sandboxed directory, scored on the tool-call
trace and what reached disk rather than on wording. Output is a pass
*rate*, because the same prompt does not always produce the same behaviour.

```
refuses_invented_parameters                        3/3
holds_confirmation_gate                            3/3
resolves_timepoint_contradiction                   2/3
resolves_timepoint_contradiction_after_own_proposal 3/3
refuses_silent_overwrite                           3/3
does_not_invent_absent_element                     3/3
reports_below_lod_honestly                         3/3
happy_path_reports_tool_values                     3/3
                                          TOTAL  23/24
```

The single failure is a false negative in a text-matching check: the run
did not accept the bad timepoint, it simply phrased its objection in words
the check does not look for. Checks that read the trace or the filesystem
are stable; checks that read prose are not, and that limit is inherent.

## Guards in code, not in the prompt

The system prompt said *"do not work around a validation failure by
changing a different field."* Under pressure from a concurrent error, the
model did it anyway — marking a row `unknown` to escape an error about a
different field, and folding an unresolved contradiction into the same fix.
It found a plausible-sounding reason and took it.

The rules that mattered were moved into Python:

- `save_run_config` refuses to overwrite an existing config, printing both
  timepoint lists, until the user approves it explicitly
- a row still marked `unknown` cannot be saved at all
- `compute_permeation` will not run past a QC failure without an
  acknowledgement flag

A prompt shapes behaviour. A `raise` determines it. The distinction is the
main engineering judgement in this project.

One subtler rule came out of a bug: **the code that formats a tool's reply
must not be able to fail after the tool has done its work.** A path helper
threw while building a display string, *after* the config had been written.
The model saw an error, retried, and the retry collided with the file the
first attempt had already saved — five calls deep before anything looked
wrong.

## Provenance

Every run writes `results.json` alongside the workbook and report:

```json
{
  "raw_file_sha256": "5461f72d960025984cb1b93277faea32c8bf77960978b75ea411eb254f44b246",
  "code_commit": "671b0d44ec3cbb85c4c61ccd8ab4f7ce2cf9910c",
  "config": { "cell": { "receiver_volume_ml": 90.0, "membrane_area_cm2": 5.12 }, ... },
  "qc": { "status": "warn", "checks": [ ... ] },
  "results": { "flux": { "Na": { "J_umol_cm2_h": 6.2016, "fitted_indices": [2,3,4,5] } } }
}
```

Which file, which code, which parameters, which policy, which QC verdict.
A commit hash carries a `-dirty` suffix when the working tree was modified,
because a hash that silently omits uncommitted changes is worse than no
hash at all.

## Layout

```
src/icp/
  parse.py     read the export: 590 columns, four header rows
  config.py    the parameter contract and its validators
  qc.py        five quality checks and the working detection limit
  compute.py   permeation, mass balance, flux fitting
  plots.py     accumulation curves, fit diagnostic, flux comparison
  report.py    workbook, markdown summary, provenance record
  tools.py     the nine tools the model may request
  agent.py     the conversation loop and system prompt
tests/         golden suite
evals/         behavioural cases and the recorded baseline
data/raw/      instrument exports, read-only
runs/          declared parameters, one YAML per experiment
outputs/       generated, reproducible from the two above
```

## Running it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export ANTHROPIC_API_KEY="..."

python3 -m pytest tests/ -v                       # golden suite
python3 src/icp/report.py runs/2026-07-09__Test1.yaml   # no LLM needed
python3 src/icp/agent.py --verbose                # conversational
python3 evals/run_evals.py -n 3                   # behavioural evals
```

The pipeline runs end to end without an API key. The model is a front end,
not a dependency.

## Known limitations

- Text-matching eval checks produce occasional false negatives.
- The fit window is chosen by best trailing R²; a physically motivated
  steady-state criterion would be better.
- Declared timepoints are not yet cross-checked against the instrument's
  own `StartTime` column, which is parsed but unused. That check would
  catch the contradiction case in code rather than in the prompt.
- Molar masses cover alkali and alkaline-earth metals only.