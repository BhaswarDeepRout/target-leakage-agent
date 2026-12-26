"""The one label audit described in DECISIONS.md.

Looks for a value, a blank or "not blank" that covers at least 1% of rows and has
almost only one outcome, in every column that is honest at the first prediction
moment. Writes results/label_audit.json once and refuses to run a second time.
"""

import json
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import binom

sys.path.insert(0, str(Path(__file__).parent))
from fetch_tables import REDUCED  # noqa: E402

COVER, PURE, CHANCE = 0.01, 0.99, 0.001
OUT = Path("results/label_audit.json")


def hits(table, column):
    """Every value of one column that is almost always followed by the same outcome."""
    outcome = table["outcome"].astype(int)
    rate = outcome.mean()
    text = table[column].astype("string")
    groups = {("value", v): text == v for v in text.value_counts()[lambda n: n >= COVER * len(table)].index}
    groups["blank", None], groups["not blank", None] = text.isna(), text.notna()
    for (kind, value), mask in groups.items():
        mask = mask.fillna(False)
        n = int(mask.sum())
        if n < COVER * len(table) or n == len(table):
            continue
        yes = int(outcome[mask].sum())
        same, base = (yes, rate) if yes >= n - yes else (n - yes, 1 - rate)
        if same / n >= PURE:
            yield {"kind": kind, "value": None if value is None else str(value)[:80], "rows": n, "row_share": round(n / len(table), 4),
                   "outcome": int(yes >= n - yes), "outcome_share": round(same / n, 4), "usual_share": round(float(base), 4),
                   "chance": float(f"{binom.sf(same - 1, n, base):.2g}")}


if __name__ == "__main__":
    if OUT.exists():
        sys.exit("The audit has already run. It runs once.")
    tables = json.loads(Path("results/tables.json").read_text("utf-8"))
    cards = json.loads(Path("configs/timeline_cards.json").read_text("utf-8"))
    labels = json.loads(Path("configs/test_b_labels.json").read_text("utf-8"))
    log, checked = [], 0
    for name, info in tables.items():
        if name in cards:
            first = cards[name]["moments"][0]["last_stage"]
            columns = [c for c, stage in cards[name]["stage"].items() if stage <= first]
        else:
            columns = [c for c, v in labels[name]["columns"].items() if v["label"] == "honest"]
        table = pd.read_csv(REDUCED / info["split"] / f"{name}.csv.gz", dtype=str)
        checked += len(columns)
        for column in columns:
            for hit in hits(table, column):
                log.append({"table": name, "split": info["split"], "column": column, **hit, "explained_by_chance": hit["chance"] >= CHANCE})
    OUT.write_text(json.dumps({"columns_checked": checked, "hits": log}, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(checked, "columns checked;", len(log), "hits;", len({(h["table"], h["column"]) for h in log if not h["explained_by_chance"]}), "columns to reread")
