"""Write EXAMPLE_CASES.md: three development cases in full, with the scripted expert's questions."""

import sys
from pathlib import Path

from run_rivals import load
from leakagent.expert import investigate
from leakagent.tools import Investigation

CHOSEN = ("dev-v1-uk_collisions-p17", "dev-v1-animal_shelter-s10")  # a pair, and a case with leaks that show only in the values


def show(case, title):
    ask = investigate(case)
    lines = [f"## {title}", "", f"**Goal:** {case.goal}", "", f"**Right answer:** {', '.join(f'`{c}`' for c in sorted(case.answer)) or 'none'}", "",
             "| Column | What it is | AUC | Filled in | Leaks |", "|---|---|---|---|---|"]
    for c in case.columns:
        step = "after the outcome" if c.kind in ("copy", "blank pattern", "hindsight wording", "id order") else f"step {c.step}"
        lines.append(f"| `{c.name}` | {'real column' if not c.planted else 'planted: ' + c.kind}{', out-of-date note' if c.stale else ''} | {c.strength:.2f} | {step} | {'**yes**' if c.name in case.answer else 'no'} |")
    lines += ["", f"The scripted expert asked {ask.questions} questions:", "", "```text"]
    for call, answer in ask.transcript:
        lines += [f"> {call}", answer or "(no reasons needed)", ""]
    return lines + ["```", ""]


if __name__ == "__main__":
    cases = {c.id: c for c in load("dev", 60, "dev-v1")[0]}
    pair, single = CHOSEN
    out = ["# Three example cases", "", "Development cases, written by `scripts/show_cases.py`. The agent sees only the goal and the answers to its questions, never the table of right answers.", "",
           "Cases 1 and 2 are a pair: the same rows, columns, values, notes and logs. Only the time of prediction changes.", ""]
    out += show(cases[f"{pair}-early"], "Case 1: a pair, early half") + show(cases[f"{pair}-late"], "Case 2: the same pair, late half") + show(cases[single], "Case 3: leaks that show in the values")
    Path("EXAMPLE_CASES.md").write_text("\n".join(out), encoding="utf-8", newline="\n")
