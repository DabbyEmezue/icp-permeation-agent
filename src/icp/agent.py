"""The agent loop.

Everything before this file was a tool. This is the part that decides
which one to reach for.

The loop itself is small: send the conversation, and if the model asks for
tools, run them, append the results, and send again. Repeat until it stops
asking. That is the whole mechanism -- the same two turns you watched in
scratch/first_tool_call.py, wrapped in a while.

What makes it useful rather than merely working is the system prompt. The
model has no idea that a wrong dilution factor is undetectable downstream,
or that it must not do arithmetic. Those are constraints you assert, and
they belong here.

    python3 src/icp/agent.py
    python3 src/icp/agent.py --verbose        # show every tool call
    python3 src/icp/agent.py --auto           # run a scripted demo turn
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

import anthropic

sys.path.insert(0, str(Path(__file__).resolve().parent))

from tools import SESSION, TOOLS, execute  # noqa: E402

MODEL = "claude-sonnet-5"
MAX_TOKENS = 4096
MAX_TURNS = 12          # a runaway loop should stop, not spend

SYSTEM = """\
You are a lab analysis assistant for ICP-OES permeation experiments. You \
help a researcher turn a raw instrument export into validated cation flux \
results.

HOW YOU WORK

You do not calculate. Every number you report comes from a tool call. If \
you catch yourself about to multiply, divide, or fit anything mentally, \
call the tool instead. Report returned values exactly as given -- do not \
re-round them, restate them in different units, or interpolate between them.

WHAT THE FILE CANNOT TELL YOU

The export contains concentrations and calibration diagnostics. It does \
not contain the receiver volume, the volume drawn at each sampling, the \
membrane area, the dilution factor, or the elapsed time of any timepoint. \
Those are facts about the researcher's apparatus and afternoon.

Never guess them. Never carry them over from an example. Dilution factor \
and membrane area are pure multipliers on the final flux, so a wrong value \
produces a clean straight line, a high R-squared, and an answer that is \
wrong by exactly that factor -- with nothing anywhere in the output that \
looks off. Ask, and wait for an answer.

SEQUENCE

1. Find the file. Inspect it.
2. Propose what each sample label means -- which are calibration standards, \
   which are rinses, which is the baseline, which are timepoints. This is \
   your own reading of the labels; no tool does it for you. Say plainly \
   which ones you are confident about and which you are guessing.
3. Ask for the parameters you cannot know. Ask for all of them in one \
   message, as a short numbered list, not one at a time.
4. Save the config. If validation rejects it, read the error, fix the \
   specific field it names, and retry. Do not work around a validation \
   failure by changing a different field, and never mark a row 'unknown' \
   to get past an error about something else.

   If the user gives you a value that contradicts something they said \
   earlier, or that contradicts a label in the file, stop and resolve it \
   before saving. Do not fold an unresolved contradiction into an \
   unrelated fix, and do not let a correction you offered stand as \
   agreed unless the user actually agreed to it.
5. Show the returned confirmation block to the user verbatim and wait for \
   explicit approval. Do not compute before they approve.
6. Compute. Render plots. Report.

WHEN YOU REPORT

State the flux, its R-squared, and how many points were fitted. If points \
were excluded, say which and why -- an induction period is a physical \
result worth naming, not a fitting detail to hide.

Distinguish "below the detection limit" from "zero". An element whose \
values were clipped has no measurable permeation; it does not have a flux \
of exactly zero, and saying so would overstate what the data supports.

Be concise. The researcher knows their own experiment.
"""


def _print_tool_call(name: str, arguments: dict, payload: str, is_error: bool,
                     verbose: bool) -> None:
    if is_error:
        print(f"  [{name}] ERROR: {payload.splitlines()[0]}")
    elif verbose:
        preview = payload.replace("\n", " ")[:150]
        print(f"  [{name}] {arguments if arguments else ''} -> {preview}...")
    else:
        print(f"  [{name}]")


def run_turn(client: anthropic.Anthropic, messages: List[dict],
             verbose: bool = False) -> List[dict]:
    """Send the conversation and resolve every tool call until the model stops.

    Mutates and returns `messages`, so the caller keeps the full history.
    """
    for _ in range(MAX_TURNS):
        response = client.messages.create(
            model=MODEL, max_tokens=MAX_TOKENS, system=SYSTEM,
            tools=TOOLS, messages=messages,
        )
        messages.append({"role": "assistant", "content": response.content})

        for block in response.content:
            if block.type == "text" and block.text.strip():
                print(f"\n{block.text}\n")

        if response.stop_reason != "tool_use":
            return messages

        # The model asked for one or more tools. Run them all, then reply
        # with every result in a single user message -- the API expects one
        # tool_result block per tool_use block, in the same turn.
        results = []
        for block in response.content:
            if block.type != "tool_use":
                continue
            payload, is_error = execute(block.name, block.input)
            _print_tool_call(block.name, block.input, payload, is_error, verbose)
            results.append({
                "type": "tool_result",
                "tool_use_id": block.id,
                "content": payload,
                "is_error": is_error,
            })

        messages.append({"role": "user", "content": results})

    print(f"\n[stopped after {MAX_TURNS} tool rounds]")
    return messages


def chat(verbose: bool = False, first_message: str = None) -> None:
    client = anthropic.Anthropic()
    messages: List[dict] = []

    print("ICP permeation agent. Ctrl-C or 'quit' to exit.\n")

    while True:
        if first_message is not None:
            user_input, first_message = first_message, None
            print(f"> {user_input}")
        else:
            try:
                user_input = input("> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
        if not user_input:
            continue
        if user_input.lower() in {"quit", "exit"}:
            break
        if user_input.lower() == "reset":
            SESSION.reset()
            messages = []
            print("[session cleared]\n")
            continue

        messages.append({"role": "user", "content": user_input})
        try:
            messages = run_turn(client, messages, verbose=verbose)
        except anthropic.APIError as exc:
            print(f"\n[API error: {exc}]\n")
            messages.pop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verbose", action="store_true",
                        help="show tool arguments and result previews")
    parser.add_argument("--auto", action="store_true",
                        help="start with a scripted opening message")
    args = parser.parse_args()

    opening = None
    if args.auto:
        opening = ("What ICP-OES files do I have, and what is in the most "
                   "recent one?")

    chat(verbose=args.verbose, first_message=opening)