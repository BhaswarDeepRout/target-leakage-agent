"""The scripted expert. It sees the goal and what the tools return, and nothing else.

It "reads" by looking wordings up in the phrase bank, so it stands for someone who
understands every sentence perfectly. It never sees a column's step or label.
"""

import re

from .phrases import BANK
from .tools import Investigation

MOMENT = {m: (p.name, s.number) for p in BANK.values() for s in p.steps for m in s.moments}


def _values(profile, label):
    part = re.search(rf"Outcome {label}: (\d+)% blank(.*?)(?:\. Outcome|\.$)", profile)
    if not part:
        return 100, {}, None
    span = re.search(r"half between ([-\d.e+]+) and ([-\d.e+]+)", part[2])
    return int(part[1]), {v: int(n) for v, n in re.findall(r"'(.*?)' (\d+)%", part[2])}, span and (float(span[1]), float(span[2]))


def looks_like_a_leak(profile, process):
    """Patterns that only appear once the outcome is known."""
    (blank_yes, top_yes, half_yes), (blank_no, top_no, half_no) = _values(profile, "yes"), _values(profile, "no")
    if abs(blank_yes - blank_no) >= 75:
        return "filled for almost one outcome only"
    if top_yes and top_no:
        if any(re.sub(r"\.\.\.$", "", v) in t for v in {**top_yes, **top_no} for key in ("yes", "no") for t in process.texts[key]):
            return "the text was written after the outcome"
        if sum(top_yes.get(v, 0) for v in top_no) <= 8 and sum(top_no.get(v, 0) for v in top_yes) <= 8 and min(sum(top_yes.values()), sum(top_no.values())) >= 85:
            return "the codes mirror the outcome"
    if half_yes and half_no and (half_yes[0] > half_no[1] or half_no[0] > half_yes[1]):
        return "the numbers split by outcome"
    return None


def investigate(case):
    ask = Investigation(case)
    name, now = next((v for m, v in MOMENT.items() if m in case.goal))
    process, found, reasons = BANK[name], [], []
    event = process.step(now).events
    for line in ask.list_columns().splitlines():
        column, trail = line.split(":")[0], line.rsplit(", ", 1)[1]
        reason = None
        if "log" in trail:
            answer = ask.filled_when(column)
            after = any(re.search(rf"\S+ \S+ after '{re.escape(e)}'", answer) for e in event)
            reason = f"filled in after '{event[0]}'" if after else None
        elif trail == "note":
            answer = ask.column_note(column)
            step = next((s.number for s in process.steps for c in s.clauses if c in answer), None)
            reason = "the note places it later" if step and step > now else None
        else:
            reason = looks_like_a_leak(ask.profile(column), process)
        if reason:
            found.append(column)
            reasons.append(f"{column}: {reason}")
    ask.submit(found, "; ".join(reasons))
    return ask
