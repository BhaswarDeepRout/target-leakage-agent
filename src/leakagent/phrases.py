"""The hand-written wordings for every step of the train and development tables.

Each step has separate wordings for the event names in the log (ev), the timing in
the notes (cl, read after "when") and the prediction moment in the goal (mo), so
that matching words does not solve a case. It also lists fields that can be planted.
"""

import re
from dataclasses import dataclass, field
from pathlib import Path

MINUTES = {"seconds": 1 / 60, "minutes": 1, "hours": 60, "days": 1440}


@dataclass
class Step:
    number: int  # position in the process, starting at 1
    card_stage: int | None  # stage on the timeline card, or None for an added moment
    gap: float  # usual minutes since the step before
    events: list
    clauses: list
    moments: list
    fields: list  # (name, kind, options)


@dataclass
class Process:
    name: str
    moments: list
    steps: list = field(default_factory=list)
    suspicious: list = field(default_factory=list)
    texts: dict = field(default_factory=dict)
    totals: list = field(default_factory=list)  # counts that run to the end of the process, for the locked test only

    def step(self, number):
        return self.steps[number - 1]

    def step_of_card_stage(self, stage):
        return next((s.number for s in self.steps if s.card_stage == stage), None)


def _split(text, mark=";"):
    return [part.strip() for part in text.split(mark) if part.strip() and part.strip() != "-"]


def _fields(text, mark=","):
    out = []
    for item in re.split(rf"{mark}\s*(?![^()]*\))", text):
        name, kind = item.strip().split(":", 1)
        options = re.fullmatch(r"c\((.*)\)", kind)
        out.append((name.strip(), "c" if options else kind.strip(), options[1].split("/") if options else None))
    return out


def load(paths=None):
    """The bank for train and development tables, or another file in the same form."""
    bank = {}
    for path in paths or sorted(Path(__file__).parent.glob("phrases_*.txt")):
        for line in path.read_text("utf-8").splitlines():
            if line.startswith("## "):
                name, moments = line[3:].split(" | moments ")
                current = bank[name] = Process(name, [int(m) for m in moments.split(",")])
            elif re.match(r"\d+ \| ", line):
                number, stage, gap, ev, cl, mo, f = [part.strip() for part in line.split(" | ")]
                amount, unit = gap.split()
                current.steps.append(Step(int(number), None if stage == "+" else int(stage), float(amount) * MINUTES[unit],
                                          _split(ev[4:]), _split(cl[4:]), _split(mo[4:]), _fields(f[3:])))
            elif line.startswith("sus: "):
                current.suspicious = _fields(line[5:], ";")
            elif line.startswith("tot: "):
                current.totals = _fields(line[5:], ";")
            elif ": " in line:
                key, rest = line.split(": ", 1)
                current.texts[key] = _split(rest)
    return bank


BANK = load()
