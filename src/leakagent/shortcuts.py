"""Three checks that a case cannot be solved without doing the work.

The models are trained on train tables and tested on development tables. Each is
also trained inside development, holding out one table at a time, and the larger
distance from 0.5 is reported, so a shortcut that exists only there is seen too.
"""

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from .rivals import Boosted
from .stats import auc

GOAL = ("moment", "match", "after_match", "note_match", "moment_late", "moment_early")


def style(cases):
    rows = []
    for case in cases:
        for place, c in enumerate(case.columns):
            n = c.note
            rows.append({"table": case.table, "case": case.id, "column": c.name, "position": place / len(case.columns), "name_length": len(c.name), "name_words": c.name.count("_") + 1,
                         "note_length": len(n), "note_words": len(n.split()), "capital": n[:1].isupper(), "full_stop": n.endswith("."), "colon": ":" in n, "bracket": "(" in n,
                         "commas": n.count(","), "has_note": bool(n), "has_log": bool(c.log), "template": -1 if c.frame is None else c.frame,
                         "leak": c.name in case.answer, "planted": c.planted, "flips": c.name in case.flips})
    return pd.DataFrame(rows)


def _model():
    return LGBMClassifier(n_estimators=150, learning_rate=0.05, num_leaves=15, min_child_samples=30, reg_lambda=5, random_state=0, n_jobs=6, verbose=-1)


def _both_ways(train, dev, fit, score, inside=True):
    outside = auc(dev["leak"].to_numpy(int), score(fit(train), dev))
    if not inside:
        return {"trained_on_train": round(outside, 4), "auc": round(outside, 4), "columns": len(dev)}
    held = np.zeros(len(dev))
    for name in dev["table"].unique():
        test = (dev["table"] == name).to_numpy()
        held[test] = score(fit(dev[~test]), dev[test])
    inside = auc(dev["leak"].to_numpy(int), held)
    return {"trained_on_train": round(outside, 4), "trained_inside_development": round(inside, 4), "auc": round(max((outside, inside), key=lambda a: abs(a - 0.5)), 4), "columns": len(dev)}


def without_the_goal(train, dev, train_cases, dev_cases, inside=True):
    """Everything except the goal, on the columns that flip. `inside` needs enough of them in development."""
    def flipping(frame, cases):
        keys = {(c.id, name) for c in cases for name in c.flips}
        return frame[[k in keys for k in zip(frame["case"], frame["column"])]].reset_index(drop=True)

    def fit(frame):
        model = Boosted(leave_out=GOAL)
        model.model = _model().fit(model._matrix(frame, fit=True), frame["leak"])
        return model

    return _both_ways(flipping(train, train_cases), flipping(dev, dev_cases), fit, lambda m, f: m.probability(f), inside)


def only_the_style(train_cases, dev_cases):
    """Note style, position and name length, plus whether there is a note or a log."""
    used = ["position", "name_length", "name_words", "note_length", "note_words", "capital", "full_stop", "colon", "bracket", "commas", "has_note", "has_log", "template"]
    return _both_ways(style(train_cases), style(dev_cases), lambda f: _model().fit(f[used].astype(float), f["leak"]), lambda m, f: m.predict_proba(f[used].astype(float))[:, 1])


def planted_or_not(dev_cases):
    """Knowing only that a column was planted."""
    f = style(dev_cases)
    a = auc(f["leak"].to_numpy(int), f["planted"].astype(float))
    return {"auc": round(max(a, 1 - a), 4), "columns": len(f), "leaks_among_planted": round(float(f.loc[f["planted"], "leak"].mean()), 4), "leaks_among_real": round(float(f.loc[~f["planted"], "leak"].mean()), 4)}


LIMITS = {"without the goal, flipping columns": (0.45, 0.55), "note style, position and name length": (0.40, 0.60), "planted or real": (0.0, 0.60)}


def run(train, dev, train_cases, dev_cases):
    found = {"without the goal, flipping columns": without_the_goal(train, dev, train_cases, dev_cases), "note style, position and name length": only_the_style(train_cases, dev_cases),
             "planted or real": planted_or_not(dev_cases)}
    for name, (low, high) in LIMITS.items():
        found[name] |= {"limit": [low, high], "passed": low <= found[name]["auc"] <= high}
    return found
