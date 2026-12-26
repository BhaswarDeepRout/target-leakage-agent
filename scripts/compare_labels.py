"""Compare the first timeline cards and labels with the blind second reading.

Reads results/label_check.json, which holds both readings as they were before any
difference was settled. Writes results/label_agreement.json. Both readers were AI
models, not people.

Each answer says whether a column is filled in before the prediction moment, after
it, or unclear. A column with three moments counts as three answers, because the
answer at each moment is what a case will use.
"""

import json
from collections import Counter
from pathlib import Path

NAMES = {"b": "before", "a": "after", "u": "unclear"}


def kappa(pairs):
    n = len(pairs)
    first, second = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    chance = sum(first[k] * second[k] for k in NAMES) / n**2
    return (sum(a == b for a, b in pairs) / n - chance) / (1 - chance) if chance < 1 else 1.0


def summary(pairs, columns_same, columns):
    clear = [(a, b) for a, b in pairs if "u" not in (a, b)]
    return {
        "columns": columns,
        "columns_fully_agreed": columns_same,
        "column_agreement": round(columns_same / columns, 3),
        "answers": len(pairs),
        "answer_agreement": round(sum(a == b for a, b in pairs) / len(pairs), 3),
        "kappa": round(kappa(pairs), 3),
        "answers_where_both_were_sure": len(clear),
        "agreement_where_both_were_sure": round(sum(a == b for a, b in clear) / len(clear), 3),
        "first_to_second": {f"{NAMES[a]} -> {NAMES[b]}": n for (a, b), n in sorted(Counter(pairs).items()) if a != b},
    }


def compare(readings):
    groups, tables, differences = {}, {}, []
    for table, entry in readings.items():
        pairs, same = [], 0
        for column, (first, second) in entry["answers"].items():
            pairs += list(zip(first, second, strict=True))
            same += first == second
            if first != second:
                differences.append({"table": table, "column": column, "first": first, "second": second})
        tables[table] = summary(pairs, same, len(entry["answers"]))
        g = groups.setdefault("test_b" if entry["split"] == "test_b" else "base", [[], 0, 0])
        g[0] += pairs
        g[1] += same
        g[2] += len(entry["answers"])
    everything = [sum((g[0] for g in groups.values()), []), sum(g[1] for g in groups.values()), sum(g[2] for g in groups.values())]
    return {"checked_by": "AI models, not people", "all": summary(*everything),
            **{k: summary(*g) for k, g in groups.items()}, "tables": tables, "differences": differences}


if __name__ == "__main__":
    result = compare(json.loads(Path("results/label_check.json").read_text("utf-8")))
    Path("results/label_agreement.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
    for name in ("all", "base", "test_b"):
        print(name, json.dumps(result[name]))
