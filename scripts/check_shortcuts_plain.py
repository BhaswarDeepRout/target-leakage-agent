"""Run the shortcut checks on the plain slice and write results/shortcut_checks_plain.json."""

import json
from pathlib import Path

import numpy as np

from run_rivals import load
from leakagent.shortcuts import LIMITS, _both_ways, _model, only_the_style, style, without_the_goal

ONE_BY_ONE = {"position": ["position"], "name length": ["name_length", "name_words"], "note": ["note_length", "note_words", "capital", "full_stop", "colon", "bracket", "commas", "has_note"]}

if __name__ == "__main__":
    train_cases, train = load("train", 200, "plain-train-v1")
    dev_cases, dev = load("dev", 20, "plain-dev-v1")
    found = {"without the goal, flipping columns": without_the_goal(train, dev, train_cases, dev_cases, inside=False), "note style, position and name length": only_the_style(train_cases, dev_cases)}
    for name, r in found.items():
        low, high = LIMITS[name]
        r |= {"limit": [low, high], "passed": low <= r["auc"] <= high}
    flips = {(c.table, f) for c in dev_cases for f in c.flips}
    found["without the goal, flipping columns"] |= {"different_columns": len(flips), "tables": len({t for t, _ in flips}), "not_done": "training inside development, because too few columns flip there"}
    # Where does the style signal come from? Each part alone, then the average inside each table.
    a, b = style(train_cases), style(dev_cases)
    parts = {k: _both_ways(a, b, lambda f, v=v: _model().fit(f[v].astype(float), f["leak"]), lambda m, f, v=v: m.predict_proba(f[v].astype(float))[:, 1]) for k, v in ONE_BY_ONE.items()}
    found["note style, position and name length"]["parts"] = {k: {x: r[x] for x in ("trained_on_train", "trained_inside_development")} for k, r in parts.items()}
    length = {k: f.groupby("leak")["note_length"].mean().round(1) for k, f in (("train", a), ("development", b))}
    found["note style, position and name length"]["average_note_length"] = {k: {"honest": float(v[False]), "leaking": float(v[True])} for k, v in length.items()}
    found["planted or real"] = {"applies": False, "why": "nothing is planted in a plain case, so every column is real"}
    Path("results/shortcut_checks_plain.json").write_text(json.dumps(found, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(found, indent=1))
