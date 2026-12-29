"""Build the plain cases once, count which real columns they use and write results/plain_cases.json."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from run_rivals import load
from leakagent.cases import LOUD
from leakagent.plain import CAP


def describe(cases):
    uses, labels = Counter(), defaultdict(set)
    for case in cases:
        for c in case.columns:
            uses[case.table, c.name] += 1
            labels[case.table, c.name].add(c.name in case.answer)
    sizes, flips = [len(c.columns) for c in cases], {(c.table, f) for c in cases for f in c.flips}
    return {
        "cases": len(cases), "tables": len({c.table for c in cases}), "in_pairs": sum(bool(c.half) for c in cases), "cases_by_table": dict(Counter(c.table for c in cases)),
        "different_goals_by_table": {t: len({c.goal for c in cases if c.table == t}) for t in dict.fromkeys(c.table for c in cases)},
        "share_with_no_leak": round(float(np.mean([not c.answer for c in cases])), 3), "share_with_an_outcome_column": round(float(np.mean([any(x.name in LOUD.get(c.table, []) for x in c.columns) for c in cases])), 3),
        "columns_shown": sum(sizes), "columns_per_case": {"smallest": min(sizes), "average": round(float(np.mean(sizes)), 1), "largest": max(sizes)},
        "leaks_per_case_when_any": round(float(np.mean([len(c.answer) for c in cases if c.answer])), 1),
        "different_real_columns": len(uses), "most_uses_of_one_column": max(uses.values()), "average_uses": round(float(np.mean(list(uses.values()))), 1),
        "columns_seen_only_honest": sum(v == {False} for v in labels.values()), "columns_seen_only_leaking": sum(v == {True} for v in labels.values()),
        "columns_seen_as_both": sum(len(v) == 2 for v in labels.values()), "flipping_columns": len(flips), "tables_with_flips": len({t for t, _ in flips}),
    }


if __name__ == "__main__":
    out = {"cap": CAP, "development": describe(load("dev", 20, "plain-dev-v1")[0]), "training": describe(load("train", 200, "plain-train-v1")[0])}
    Path("results/plain_cases.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(out, indent=1))
