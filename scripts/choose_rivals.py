"""Choose how each rival is fitted, on train tables only. Writes results/rival_choices.json.

For each kind of case, every option is fitted on four fifths of the train tables and
scored on the rest, five times. No development case is read here.
"""

import json
import sys
import time
from pathlib import Path

import pandas as pd

from run_rivals import load
from leakagent.meaning import MODELS, Embedder, MeaningBoosted, MeaningRules, add_meaning
from leakagent.rivals import Boosted, Rules, Scan, mean_score

FOLDS, TRIES = 5, 400


def held_out(make, train, kind):
    """Average case score on train tables that the rival was not fitted on."""
    names, flags = sorted(train["table"].unique()), pd.Series(False, index=train.index)
    for k in range(FOLDS):
        test = train["table"].isin(names[k::FOLDS]).to_numpy()
        flags[test] = make(train[~test].reset_index(drop=True)).flag(train[test])
    scored = train["kind"] == kind
    return round(mean_score(train[scored].reset_index(drop=True), flags[scored].to_numpy()), 4)


def fit_on(kind):
    """Limits are set on cases of this kind, whatever the rival learns from."""
    def boosted(make):
        return lambda t: make().fit(t, only=kind)
    return {"1 scan": lambda t: Scan().fit(t[t["kind"] == kind].reset_index(drop=True)), "2 rules": lambda t: Rules().fit(t[t["kind"] == kind].reset_index(drop=True), tries=TRIES),
            "3 LightGBM": boosted(Boosted)}


if __name__ == "__main__":
    start = time.time()
    original, first = load("train", 300, "train-v1")
    plain, second = load("train", 200, "plain-train-v1")
    first["kind"], second["kind"] = "original", "plain"
    both, cases = pd.concat([first, second], ignore_index=True), original + plain
    path = Path("results/rival_choices.json")
    sets = {"original": {"original": both["kind"] == "original"}, "plain": {"plain only": both["kind"] == "plain", "both kinds": both["kind"] != ""}}

    def record(kind, name, make, part):
        """Each score is saved at once, so a stopped run goes on where it left off."""
        read = lambda: json.loads(path.read_text("utf-8")) if path.exists() else {}
        if name not in read().get(kind, {}):
            found = held_out(make, part, kind)
            saved = read()  # again, because another process may have written meanwhile
            saved.setdefault(kind, {})[name] = found
            path.write_text(json.dumps({k: dict(sorted(v.items())) for k, v in sorted(saved.items())}, indent=1) + "\n", encoding="utf-8", newline="\n")
        print(kind, name, read()[kind][name], f"{time.time() - start:.0f}s", flush=True)

    for kind in ("plain", "original"):
        for label, rows in sets[kind].items():
            for name, make in fit_on(kind).items():
                if name == "3 LightGBM" or label != "both kinds":  # the scan and the rules only have limits, set on the kind they are used on
                    record(kind, f"{name}, {label}", make, both[rows].reset_index(drop=True))
    for model in sys.argv[1:] or MODELS:  # name one model to share the work between two processes
        embed = Embedder(model)
        frame = add_meaning(both, cases, [], embed)[0]
        print(model, "vectors ready", f"{time.time() - start:.0f}s", flush=True)
        for kind in ("plain", "original"):
            for label, rows in sets[kind].items():
                part = frame[rows].reset_index(drop=True)
                if label != "both kinds":
                    record(kind, f"6 rules, {model}, {label}", lambda t: MeaningRules().fit(t[t["kind"] == kind].reset_index(drop=True), tries=TRIES), part)
                record(kind, f"6 LightGBM, {model}, {label}", lambda t: MeaningBoosted(embed).fit(t, only=kind), part)
