"""How big a lead over the best rival could locked test A detect?

Uses the spread between tables of the difference between two systems on the same
cases, on train and development tables only. Rivals 2 and 3 are scored on train
tables they were not fitted on. Test A has 11 tables and about 36 cases for each.
Rival 6 is compared as well, and it is the best rival on the original cases.
Writes results/test_a_power.json.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student

from run_rivals import load
from leakagent.meaning import Embedder, MeaningBoosted, add_meaning
from leakagent.rivals import Boosted, Rules, Scan, answers_from
from leakagent.score import evaluate

TABLES, CASES = 11, 36


def by_table(cases, frame, flagged):
    return evaluate(cases, answers_from(frame, flagged))["case_scores"]


def detectable(spread, tables=TABLES):
    """The true lead whose 95% interval stays above zero in 8 of 10 repeats."""
    return float((student.ppf(0.975, tables - 1) + student.ppf(0.8, tables - 1)) * spread / np.sqrt(tables))


if __name__ == "__main__":
    train_cases, train = load("train", 300, "train-v1")
    dev_cases, dev = load("dev", 60, "dev-v1")
    names, scores = sorted(train["table"].unique()), {}
    for label, make in (("scan", Scan), ("rules", lambda: Rules()), ("LightGBM", Boosted)):
        found = by_table(dev_cases, dev, make().fit(train).flag(dev))
        for k in range(5):
            held = train["table"].isin(names[k::5]).to_numpy()
            part = train[held].reset_index(drop=True)
            keep = [c for c in train_cases if c.table in names[k::5]]
            rival = make()
            rival = rival.fit(train[~held].reset_index(drop=True), tries=400) if label == "rules" else rival.fit(train[~held].reset_index(drop=True))
            found |= by_table(keep, part, rival.flag(part))
        scores[label] = found
    more_cases, more = load("train", 200, "plain-train-v1")
    train["kind"], more["kind"] = "original", "plain"
    embed = Embedder("bge-small-en-v1.5")
    both, ready = add_meaning(pd.concat([train, more], ignore_index=True), train_cases + more_cases, [dev], embed)
    part = both[both["kind"] == "original"].reset_index(drop=True)
    found = by_table(dev_cases, ready, MeaningBoosted(embed).fit(part, only="original").flag(ready))
    for k in range(5):
        held = part["table"].isin(names[k::5]).to_numpy()
        test = part[held].reset_index(drop=True)
        rival = MeaningBoosted(embed).fit(part[~held].reset_index(drop=True), only="original")
        found |= by_table([c for c in train_cases if c.table in names[k::5]], test, rival.flag(test))
    scores["meaning matcher"] = found
    extra = Path("results/llm_dev.json")
    frame = pd.DataFrame(scores)
    frame["scripted expert"] = 1.0
    frame["table"] = {c.id: c.table for c in train_cases + dev_cases}
    if extra.exists():
        for label, r in json.loads(extra.read_text("utf-8")).items():
            frame[label] = pd.Series(r["case_scores"])
    rng, rows = np.random.default_rng(0), {}
    for base in ("rules", "meaning matcher"):
        for label in [c for c in frame.columns if c not in ("table", base)]:
            if base == "rules" and label == "meaning matcher":
                continue  # the same pair is listed the other way round
            gap = (frame[label] - frame[base]).dropna()
            groups = [g.to_numpy() for _, g in gap.groupby(frame.loc[gap.index, "table"])]
            # Draw 36 cases per table, as test A will have, and take the spread between tables.
            spread = float(np.mean([np.std([rng.choice(g, CASES).mean() for g in groups], ddof=1) for _ in range(500)]))
            rows[f"{label} minus {base}"] = {"tables": len(groups), "mean_gap": round(float(np.mean([g.mean() for g in groups])), 3), "spread_between_tables": round(spread, 3), "detectable_lead": round(detectable(spread), 3)}
    result = {"test_a_tables": TABLES, "cases_per_table": CASES, "limit": 0.15, "comparisons": rows,
              "score_by_table": {label: frame.groupby("table")[label].mean().dropna().round(3).to_dict() for label in frame.columns if label != "table"}}
    Path("results/test_a_power.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
    for name, r in rows.items():
        print(name, r)
