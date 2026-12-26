"""Cases as plain text answers, for training on a GPU machine.

`pack` runs every tool once and keeps only the texts, so no table row is needed or sent.
`LeakCase` answers from those texts. It needs only the standard library, and its public
methods are the tools that TRL offers to the model.
"""

import json

SYSTEM = """You check tables for target leakage. A column leaks if its value is filled in after the time of prediction, because it would not be known yet when the prediction is made. A column that is already filled in at that time does not leak, however well it predicts. Many tables have no leaking column at all.
Investigate with the tools, then call submit exactly once with the leaking columns, or an empty list if there are none. You may ask at most {limit} questions before you submit. A log is more reliable than a note."""


def pack(case):
    """Everything an agent can learn about a case, and its answer. Runs on the laptop."""
    from .tools import Investigation, limit_of

    ask = Investigation(case)
    ask._ask = lambda call, answer: answer
    names = [c.name for c in case.columns]
    texts = {"list_columns()": ask.list_columns()}
    for tool in ("column_note", "profile", "strength", "filled_when"):
        texts |= {f"{tool}({n})": getattr(ask, tool)(n) for n in names}
    texts |= {f"compare({a}, {b})": ask.compare(a, b) for i, a in enumerate(names) for b in names[i + 1 :]}
    return {"id": case.id, "table": case.table, "kind": "plain" if case.id.startswith("plain") else "original", "pair": case.pair, "goal": case.goal, "limit": limit_of(case), "columns": names, "texts": texts, "answer": sorted(case.answer)}


def prompt_of(packed):
    return [{"role": "system", "content": SYSTEM.format(limit=packed["limit"])}, {"role": "user", "content": packed["goal"]}]


def case_score(answer, submitted):
    if submitted is None:
        return 0.0
    answer, submitted = set(answer), set(submitted)
    return 2 * len(answer & submitted) / (len(answer) + len(submitted)) if answer else float(not submitted)


class LeakCase:
    """One case. Helper names start with an underscore, or TRL would offer them as tools."""

    def reset(self, packed="", **_):
        self._case, self._questions, self._submitted, self._bad = json.loads(packed), 0, None, 0
        return None  # the goal is already in the prompt, and the answer must never be shown

    def _ask(self, call):
        if self._submitted is not None:
            self._bad += 1
            return "The case is closed."
        if self._questions >= self._case["limit"]:
            return "No questions left. Submit your answer."
        self._questions += 1
        if call not in self._case["texts"]:
            self._bad += 1
            return "no such column"
        return self._case["texts"][call]

    def list_columns(self) -> str:
        """
        List every column with its type, share blank, and whether it has a note or a log.
        """
        return self._ask("list_columns()")

    def column_note(self, column: str) -> str:
        """
        The data dictionary's description of a column.

        Args:
            column: exact column name
        """
        return self._ask(f"column_note({column})")

    def profile(self, column: str) -> str:
        """
        Example values, and how values and blanks differ by outcome.

        Args:
            column: exact column name
        """
        return self._ask(f"profile({column})")

    def strength(self, column: str) -> str:
        """
        How well a column predicts the outcome alone (AUC).

        Args:
            column: exact column name
        """
        return self._ask(f"strength({column})")

    def filled_when(self, column: str) -> str:
        """
        How a column's fill dates compare with named events.

        Args:
            column: exact column name
        """
        return self._ask(f"filled_when({column})")

    def compare(self, column_a: str, column_b: str) -> str:
        """
        How often two columns match or are blank together.

        Args:
            column_a: exact column name
            column_b: exact column name
        """
        order = [c for c in self._case["columns"] if c in (column_a, column_b)]
        return self._ask(f"compare({', '.join(order if len(order) == 2 else (column_a, column_b))})")

    def submit(self, columns: list[str], reasons: str = "") -> str:
        """
        End the case and name the leaking columns.

        Args:
            columns: the leaking columns, or an empty list if there are none
            reasons: why, in a few words
        """
        if self._submitted is None:
            self._submitted = [str(c) for c in columns]
        return "Case closed."


TOOLS = [LeakCase.list_columns, LeakCase.column_note, LeakCase.profile, LeakCase.strength, LeakCase.filled_when, LeakCase.compare, LeakCase.submit]


def reward(environments, completions, **_):
    """Case score, minus 0.01 for each question and 0.1 for each malformed call, never below 0."""
    out = []
    for e, messages in zip(environments, completions):
        failed = sum(m.get("role") == "tool" and str(m.get("content", "")).startswith("{'error'") for m in messages)
        out.append(max(0.0, case_score(e._case["answer"], e._submitted) - 0.01 * e._questions - 0.1 * (e._bad + failed)))
    return out
