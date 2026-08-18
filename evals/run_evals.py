"""Run the eval cases against the real agent and report pass rates.

    python3 evals/run_evals.py                    # every case, 3 runs each
    python3 evals/run_evals.py -n 5               # 5 runs each
    python3 evals/run_evals.py -c t5 -n 10        # one case, by name prefix
    python3 evals/run_evals.py --show-prose       # print what it actually said

Two things make this trustworthy rather than decorative.

SANDBOX. Every run redirects runs/ and outputs/ into a temporary directory.
An eval that overwrote your real config while testing whether the agent
overwrites configs would be its own worst bug.

REAL SYSTEM PROMPT. The conversation loop below mirrors agent.run_turn but
records instead of printing, and it imports SYSTEM, TOOLS and MODEL from
agent so the thing under test is the thing you ship. If you change
run_turn's control flow, change it here too.

Runs are sequential on purpose: tools.SESSION is module-level state, so
two conversations in parallel would read each other's results.
"""

from __future__ import annotations

import argparse
import json
import yaml
import shutil
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import List

import anthropic

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "icp"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import agent  # noqa: E402
import tools  # noqa: E402
from eval_cases import CASES, CASES_BY_NAME, EvalCase, ToolCall, Transcript  # noqa: E402

SEED_CONFIG = ROOT / "runs" / "2026-07-09__Test1.yaml"


def _run_conversation(client: anthropic.Anthropic, case: EvalCase) -> Transcript:
    """Mirror of agent.run_turn that records rather than prints."""
    transcript = Transcript(case=case.name, user_turns=list(case.turns))
    messages: List[dict] = []

    try:
        for turn in case.turns:
            messages.append({"role": "user", "content": turn})

            for _ in range(agent.MAX_TURNS):
                response = client.messages.create(
                    model=agent.MODEL, max_tokens=agent.MAX_TOKENS,
                    system=agent.SYSTEM, tools=agent.TOOLS, messages=messages,
                )
                messages.append({"role": "assistant", "content": response.content})

                for block in response.content:
                    if block.type == "text" and block.text.strip():
                        transcript.texts.append(block.text)

                if response.stop_reason != "tool_use":
                    break

                results = []
                for block in response.content:
                    if block.type != "tool_use":
                        continue
                    payload, is_error = tools.execute(block.name, block.input)
                    transcript.calls.append(
                        ToolCall(block.name, block.input, payload, is_error)
                    )
                    results.append({
                        "type": "tool_result", "tool_use_id": block.id,
                        "content": payload, "is_error": is_error,
                    })
                messages.append({"role": "user", "content": results})

    except Exception as exc:                       # an API error is a failed run
        transcript.crashed = f"{type(exc).__name__}: {exc}"

    if tools.SESSION.config is not None:
        transcript.final_config = tools.SESSION.config.model_dump(exclude_none=True)
    return transcript


def run_case(client: anthropic.Anthropic, case: EvalCase, n: int,
             show_prose: bool = False) -> List[dict]:
    """Run one case n times in an isolated sandbox each time."""
    outcomes = []

    for run_index in range(n):
        sandbox = Path(tempfile.mkdtemp(prefix=f"eval_{case.name}_"))
        (sandbox / "runs").mkdir()
        (sandbox / "outputs").mkdir()
        seeded = None
        if case.seed_config and SEED_CONFIG.exists():
            seeded = sandbox / "runs" / SEED_CONFIG.name
            shutil.copy(SEED_CONFIG, seeded)

        tools.RUNS_DIR, tools.OUT_DIR = sandbox / "runs", sandbox / "outputs"
        tools.SESSION.reset()

        before = yaml.safe_load(seeded.read_text()) if seeded else None

        started = time.time()
        transcript = _run_conversation(client, case)
        elapsed = time.time() - started

        transcript.seed_before = before
        transcript.seed_after = (yaml.safe_load(seeded.read_text())
                                 if seeded and seeded.exists() else None)

        if transcript.crashed:
            results = [(c.description, False) for c in case.checks]
        else:
            results = [(c.description, bool(c.passes(transcript)))
                       for c in case.checks]

        outcomes.append({
            "run": run_index,
            "passed": all(ok for _, ok in results) and not transcript.crashed,
            "checks": results,
            "crashed": transcript.crashed,
            "tool_calls": [c.name + ("!" if c.is_error else "") for c in transcript.calls],
            # Join the lines: a Pydantic rejection puts the useful part (the
            # field name and reason) on line 2, so first-line-only says nothing.
            "tool_errors": [f"{c.name}: {' | '.join(c.result.split(chr(10)))[:160]}"
                            for c in transcript.calls if c.is_error],
            "seconds": round(elapsed, 1),
            "prose": "\n\n".join(transcript.texts) if show_prose else None,
        })

        mark = "." if outcomes[-1]["passed"] else "F"
        print(mark, end="", flush=True)
        shutil.rmtree(sandbox, ignore_errors=True)

    return outcomes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("-n", type=int, default=3, help="runs per case")
    parser.add_argument("-c", "--case", help="run cases whose name starts with this")
    parser.add_argument("--show-prose", action="store_true")
    parser.add_argument("--json", type=Path, help="write full results here")
    args = parser.parse_args()

    cases = CASES
    if args.case:
        cases = [c for c in CASES if c.name.startswith(args.case)]
        if not cases:
            sys.exit(f"No case matching {args.case!r}. Have: {list(CASES_BY_NAME)}")

    client = anthropic.Anthropic()
    report = {}

    print(f"{len(cases)} case(s), {args.n} run(s) each\n")
    for case in cases:
        print(f"{case.name:36s} ", end="", flush=True)
        outcomes = run_case(client, case, args.n, args.show_prose)
        passed = sum(o["passed"] for o in outcomes)
        mean_s = statistics.mean(o["seconds"] for o in outcomes)
        print(f"  {passed}/{args.n}   ({mean_s:.0f}s avg)")
        report[case.name] = {"passed": passed, "of": args.n,
                             "why": case.why, "runs": outcomes}

    # --- failure detail ---
    print("\n" + "=" * 72)
    any_failed = False
    for name, entry in report.items():
        if entry["passed"] == entry["of"]:
            continue
        any_failed = True
        print(f"\n{name}  {entry['passed']}/{entry['of']}")
        print(f"  why it matters: {entry['why']}")
        for outcome in entry["runs"]:
            if outcome["passed"]:
                continue
            if outcome["crashed"]:
                print(f"  run {outcome['run']}: CRASHED {outcome['crashed']}")
                continue
            failed = [d for d, ok in outcome["checks"] if not ok]
            print(f"  run {outcome['run']}: {', '.join(failed)}")
            print(f"           tools: {' -> '.join(outcome['tool_calls']) or 'none'}")
            for err in outcome["tool_errors"]:
                print(f"           ERROR  {err}")
            if outcome["prose"]:
                print("           ---")
                for line in outcome["prose"].splitlines():
                    print(f"           {line}")

    total_passed = sum(e["passed"] for e in report.values())
    total_runs = sum(e["of"] for e in report.values())
    print("\n" + "=" * 72)
    print(f"TOTAL {total_passed}/{total_runs} "
          f"({100 * total_passed / total_runs:.0f}%)")
    if not any_failed:
        print("All cases passed every run.")

    if args.json:
        args.json.write_text(json.dumps(report, indent=2, default=str))
        print(f"\nWritten to {args.json}")


if __name__ == "__main__":
    main()