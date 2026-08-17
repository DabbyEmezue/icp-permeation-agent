"""Step 7: one tool call, unrolled so you can watch it happen.

This is not the agent. It is the smallest possible thing that shows the
mechanism the agent is built from, printed at every stage.

The important thing to notice: the model cannot run your code. It can only
send back a request saying "please call inspect_workbook with these
arguments". You are the one who executes it. That is the entire safety
story of this project -- nothing happens that you did not run yourself.

    python3 scratch/first_tool_call.py data/raw/2026-07-09__Test1.xlsx
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import anthropic

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "icp"))

from parse import load  # noqa: E402

MODEL = "claude-sonnet-5"


# --- 1. the function -------------------------------------------------
# Ordinary Python. Nothing about it knows an LLM exists.

def inspect_workbook(path: str) -> dict:
    run = load(ROOT / path)
    return {
        "n_samples": len(run.concentrations),
        "elements": run.elements,
        "wavelengths": run.wavelengths,
        "sample_labels": run.labels,
        "calibration_r2": {k: round(v, 5) for k, v in run.calibration_r2.items()},
        "instrument_lod_ppm": {k: round(v, 6) for k, v in run.lod.items()},
    }


# --- 2. the description ----------------------------------------------
# This is what the model sees. It never sees the code above -- only this.
# The description is prompt engineering: it is how you steer when the tool
# gets used and what gets passed to it.

TOOLS = [
    {
        "name": "inspect_workbook",
        "description": (
            "Read an ICP-OES export and report its structure: how many samples, "
            "which elements were measured, the sample labels in run order, and "
            "calibration diagnostics. Use this before answering any question "
            "about the contents of a run."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Path to the export, relative to the project root.",
                }
            },
            "required": ["path"],
        },
    }
]


def banner(text: str) -> None:
    print(f"\n{'=' * 70}\n{text}\n{'=' * 70}")


def main(path: str) -> None:
    client = anthropic.Anthropic()

    messages = [
        {
            "role": "user",
            "content": (
                f"I have an ICP-OES export at {path}. What is in it? "
                "Tell me which rows look like calibration standards and which "
                "look like experimental timepoints."
            ),
        }
    ]

    # --- turn 1: ask -------------------------------------------------
    banner("TURN 1  ->  sending the question")
    print(messages[0]["content"])

    response = client.messages.create(
        model=MODEL, max_tokens=1024, tools=TOOLS, messages=messages
    )

    banner(f"TURN 1  <-  stop_reason = {response.stop_reason}")
    for block in response.content:
        if block.type == "text":
            print(f"[text]     {block.text}")
        elif block.type == "tool_use":
            print(f"[tool_use] name  = {block.name}")
            print(f"           input = {json.dumps(block.input)}")
            print(f"           id    = {block.id}")

    if response.stop_reason != "tool_use":
        print("\nThe model answered without calling anything. Nothing to execute.")
        return

    # --- execute -----------------------------------------------------
    # The model asked. We decide whether to comply, and we run it.
    tool_call = next(b for b in response.content if b.type == "tool_use")

    banner("EXECUTING  (this is your Python, not the model's)")
    try:
        result = inspect_workbook(**tool_call.input)
        payload, is_error = json.dumps(result, indent=2), False
    except Exception as exc:                      # errors go back as content
        payload, is_error = f"{type(exc).__name__}: {exc}", True
    print(payload[:600] + (" ..." if len(payload) > 600 else ""))

    # --- turn 2: hand the result back --------------------------------
    # The model has no memory between calls, so the whole exchange goes
    # back every time: your question, its request, and now the answer.
    messages.append({"role": "assistant", "content": response.content})
    messages.append(
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": tool_call.id,
                    "content": payload,
                    "is_error": is_error,
                }
            ],
        }
    )

    banner("TURN 2  ->  sending the result back")
    final = client.messages.create(
        model=MODEL, max_tokens=1024, tools=TOOLS, messages=messages
    )

    banner(f"TURN 2  <-  stop_reason = {final.stop_reason}")
    for block in final.content:
        if block.type == "text":
            print(block.text)

    usage = final.usage
    print(f"\n[tokens in={usage.input_tokens} out={usage.output_tokens}]")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/raw/2026-07-09__Test1.xlsx")