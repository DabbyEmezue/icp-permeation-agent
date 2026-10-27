# ICP permeation agent

A membrane separates two compartments. Ions cross it. At a handful of timepoints, I draw a small aliquot from the receiver, dilute it, and put it through the ICP-OES. The instrument gives me back concentrations for each element at each timepoint, plus its own calibration diagnostics.
But the insight I actually want is the flux, how fast each ion crosses a unit area of membrane:
J=(1/A). (dn/dt)

To get from concentrations to that, I need to convert to moles, correct for the fact that every aliquot I drew removed analyte (ions) from the receiver, plot cumulative permeation against time, and fit a straight line through the steady-state part, after the lag, before anything saturates.

Where the information actually lives:
This is the part that determined the whole architecture.
The instrument file contains concentrations, detection limits, calibration R2, replicate RSD. It knows what it measured. It does not know the receiver volume, the volume drawn at each sampling, the membrane area, the dilution factor, or the elapsed time of any timepoint.
Those are facts about the apparatus and about my afternoon. They either live in a lab notebook, or in my head. And I can’t derive them from the file as there’s no signature in the data that says “this was a 90 mL receiver.”
So the analysis has two halves that I had to fuse: what the machine saw, and what the researcher did. Neither is sufficient. Everything downstream is arithmetic once I have both.
This reframes the problem. The hard part isn’t the computation; the computation is a hundred lines of numpy. The hard part is reliably extracting the second half from a human, without inventing any of it, and pinning it down in a form that survives.

Why the missing half is dangerous specifically:
Dilution factor and membrane area are pure multipliers on the final answer.
If I get either wrong, I don’t get an error, I get a beautifully straight line, a high R2, sensible-looking units, and a number that’s wrong by exactly that factor. There is nothing anywhere in the output that looks off. That’s a different failure class from a crash, and it’s the one that ends up in a thesis.
Same for a wrong timepoint. In one case a single mis-entered time gave a Na flux of 4.59 instead of 6.20, a 26% error, with R2 still at 0.983.
So the design constraint writes itself: the model must never supply a parameter it wasn’t told. Not from a plausible default, not carried over from an earlier example, not inferred from spacing that looks regular.

The mapping:
The agent is a loop over a fixed set of functions. The physical system maps onto it like this:
The model’s job is the two ends. At the front, elicitation: read the file, map cryptic sample labels to timepoints, work out what’s missing, ask for it, notice when what you’re told contradicts itself. At the back, interpretation: what does a lag phase of this length suggest, why is Mg behaving differently from Na, is this QC warning something you should care about.
Everything in the middle is deterministic code. Parsing, unit conversion, the sampling correction, the fit, the QC checks. Tested against a golden dataset. The model calls it and reports what comes back, the system prompt forbids it from doing arithmetic mentally, because an LLM that does its own multiplication is an LLM that occasionally does it wrong in a way nothing catches.
The seam between them is a config file. This is the piece I’d emphasise most. Every elicited parameter gets written to a YAML file with a schema and validators before any computation happens. A chat forgets by design; a config file remembers. It’s also what makes the whole thing reproducible, the pipeline runs end to end with no API key at all, because the model’s only lasting contribution is that file. The model is a front end, not a dependency.

Where physical reality gets to overrule the human:
The most interesting guards are the ones where the system has a second source of truth.
The instrument records when each sample was aspirated. So if someone declares a one-hour gap between two timepoints and the instrument’s own clock shows ten minutes, that’s a contradiction Python can catch and the model can’t argue its way around. Same idea with the practical detection limit: the instrument claimed a Na LOD of 0.00075 ppm, but the 0.1 ppm standard read 0.042, so the real working limit comes from the calibration residuals, not from the number the instrument printed. That changes which results are defensible.
This is where I’d land the general point: the agent’s reliability doesn’t come from being smart about ambiguity. It comes from every ambiguity having a physical cross-check somewhere in the file, and from the system being built to look for it. Where a cross-check exists, it’s a hard gate in code. Where none exists, the only correct behaviour is to stop and ask.

The thing that generalises:
An autonomous experimentation system has the same shape at every scale: instrument output is one input, experimental intent is another, and the failure mode that matters isn’t the crash but the plausible wrong number that no one questions. The engineering is almost entirely about deciding which of the two the model is allowed to touch, and putting the load-bearing constraints somewhere a language model can’t reason its way around.
