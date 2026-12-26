"""The questions an investigator can ask about one case. Every answer is plain facts."""

from collections import Counter

import numpy as np

from .stats import as_number

LIMIT = 12


def limit_of(case):
    """12 questions, or two more than the number of columns if that is larger."""
    return max(LIMIT, len(case.columns) + 2)


def duration(minutes):
    size = abs(minutes)
    for unit, length in (("days", 1440), ("hours", 60), ("minutes", 1)):
        if size >= 2 * length or (unit == "minutes" and size >= 1):
            count = round(size / length)
            return f"{count} {unit if count != 1 else unit[:-1]}"
    return f"{max(1, size * 60):.0f} seconds"


def short(value, width=30):
    text = str(value)
    return text if len(text) <= width else text[: width - 3] + "..."


class Investigation:
    """Counts the questions and keeps the answers. Public methods are the tools."""

    def __init__(self, case):
        self._case, self._columns = case, {c.name: c for c in case.columns}
        self.questions, self.submitted, self.transcript = 0, None, []
        self._limit = limit_of(case)

    def _ask(self, call, answer):
        if self.submitted is not None:
            return "The case is closed."
        if self.questions >= self._limit:
            return "No questions left. Submit your answer."
        self.questions += 1
        self.transcript.append((call, answer))
        return answer

    def _get(self, name):
        return self._columns.get(name)

    def list_columns(self):
        """List every column with its type, share blank, and whether it has a note or a log."""
        lines = []
        for c in self._case.columns:
            has = "+".join(k for k, v in (("note", c.note), ("log", c.log)) if v) or "none"
            lines.append(f"{c.name}: {c.type}, {1 - c.share_filled:.0%} blank, {has}")
        return self._ask("list_columns()", "\n".join(lines))

    def column_note(self, column):
        """The data dictionary's description of a column."""
        c = self._get(column)
        return self._ask(f"column_note({column})", (c.note or "no description") if c else "no such column")

    def filled_when(self, column):
        """How a column's fill dates compare with named events."""
        c = self._get(column)
        if not c:
            return self._ask(f"filled_when({column})", "no such column")
        if not c.log:
            return self._ask(f"filled_when({column})", "no log")
        names = self._case_events()
        parts = ["at the same time as '%s'" % names[n] if abs(gap) < 1e-6 else f"{duration(gap)} {'after' if gap > 0 else 'before'} '{names[n]}'" for n, gap in c.log]
        return self._ask(f"filled_when({column})", "Middle fill time: " + "; ".join(parts) + ".")

    def _case_events(self):
        return self._case.events

    def profile(self, column):
        """Example values, and how values and blanks differ by outcome."""
        c = self._get(column)
        if not c:
            return self._ask(f"profile({column})", "no such column")
        y, blank = self._case.y, np.array([v is None or v != v for v in c.values])
        number = as_number(c.values) if c.type == "number" else None
        parts = []
        for label, side in (("yes", 1), ("no", 0)):
            mask = (y == side) & ~blank
            text = f"Outcome {label}: {blank[y == side].mean():.0%} blank"
            if mask.any():
                if number is not None:
                    low, mid, high = np.nanquantile(number[mask], [0.25, 0.5, 0.75])
                    text += f", middle {mid:.4g}, half between {low:.5g} and {high:.5g}"
                else:
                    top = Counter(short(c.values[i]) for i in np.flatnonzero(mask)).most_common(3)
                    text += ", " + ", ".join(f"'{v}' {n / mask.sum():.0%}" for v, n in top)
            parts.append(text)
        return self._ask(f"profile({column})", ". ".join(parts) + ".")

    def strength(self, column):
        """How well a column predicts the outcome alone (AUC, 0.5 is useless, 1 is perfect)."""
        c = self._get(column)
        return self._ask(f"strength({column})", f"AUC {c.strength:.2f}" if c else "no such column")

    def compare(self, column_a, column_b):
        """How often two columns match or are blank together."""
        a, b = self._get(column_a), self._get(column_b)
        call = f"compare({column_a}, {column_b})"
        if not a or not b:
            return self._ask(call, "no such column")
        same = np.mean([x == z and x is not None for x, z in zip(a.values, b.values)])
        both = np.mean([x is None and z is None for x, z in zip(a.values, b.values)])
        return self._ask(call, f"Same value in {same:.0%} of rows, both blank in {both:.0%}.")

    def submit(self, columns, reasons=""):
        """End the case and name the leaking columns. An empty list means none."""
        if self.submitted is None:
            self.submitted = [str(c) for c in columns]
            self.transcript.append((f"submit({', '.join(self.submitted) or 'none'})", reasons))
        return "Case closed."
