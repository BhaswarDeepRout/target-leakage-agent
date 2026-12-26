"""Write EXAMPLE_CASES.md: three original and three plain development cases in full."""

import sys
from pathlib import Path

from run_rivals import load
from leakagent.cases import _json
from leakagent.expert import investigate
from leakagent.tools import Investigation

CHOSEN = ("dev-v1-uk_collisions-p17", "dev-v1-animal_shelter-s10")  # a pair, and a case with leaks that show only in the values

PLAIN = (("plain-dev-v1-rail_crossings-p9-early", "a pair, early half. In the late half the moment is the collision itself, both leaks are known by then, and the right answer is none"),
         ("plain-dev-v1-garment_teams-s2", "the published notes say what each column measures, but not when"), ("plain-dev-v1-uk_collisions-s1", "no notes at all, so only the names help"))


def show_plain(case, title):
    stages = _json("configs/timeline_cards.json")[case.table]["stages"]
    lines = [f"## {title}", "", f"**Goal:** {case.goal}", "", f"**Right answer:** {', '.join(f'`{c}`' for c in sorted(case.answer)) or 'none'}", "",
             "| Column | Published note, as the agent sees it | AUC | Filled in at | Leaks |", "|---|---|---|---|---|"]
    for c in case.columns:
        lines.append(f"| `{c.name}` | {(c.note or 'no description').replace('|', '/')} | {c.strength:.2f} | {stages[c.step - 1]} | {'**yes**' if c.name in case.answer else 'no'} |")
    ask, first = Investigation(case), case.columns[0].name
    return lines + ["", "The other tools on the first column:", "", "```text", f"> filled_when({first})", ask.filled_when(first), "", f"> profile({first})", ask.profile(first), "```", ""]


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
    out = ["# Three original example cases", "", "Development cases, written by `scripts/show_cases.py`. The agent sees only the goal and the answers to its questions, never the table of right answers.", "",
           "Cases 1 and 2 are a pair: the same rows, columns, values, notes and logs. Only the time of prediction changes.", ""]
    out += show(cases[f"{pair}-early"], "Case 1: a pair, early half") + show(cases[f"{pair}-late"], "Case 2: the same pair, late half") + show(cases[single], "Case 3: leaks that show in the values")
    plain = {c.id: c for c in load("dev", 20, "plain-dev-v1")[0]}
    out += ["# Three plain example cases", "", "Real columns and published notes only. The last two columns of each table are the answer, which the agent never sees.", ""]
    for number, (id_, about) in enumerate(PLAIN, 1):
        out += show_plain(plain[id_], f"Plain case {number}: {about}")
    Path("EXAMPLE_CASES.md").write_text("\n".join(out), encoding="utf-8", newline="\n")
