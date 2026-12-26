"""Rivals 1, 2, 3 and 6 on both development slices, fitted as chosen on train tables.

Writes results/rivals_dev.json (the 300 original cases) and results/rivals_plain.json
(the 100 plain cases). The two are never averaged.
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from run_rivals import load, summary
from leakagent.expert import investigate
from leakagent.meaning import MODELS, Embedder, MeaningBoosted, MeaningRules, add_meaning
from leakagent.rivals import Boosted, Rules, Scan, answers_from

FILES = {"original": Path("results/rivals_dev.json"), "plain": Path("results/rivals_plain.json")}


def best(options, start):
    """The option with the highest held-out train score among those that start like this."""
    return max((k for k in options if k.startswith(start)), key=options.get)


if __name__ == "__main__":
    start, choices = time.time(), json.loads(Path("results/rival_choices.json").read_text("utf-8"))
    train_cases, train = load("train", 300, "train-v1")
    more_cases, more = load("train", 200, "plain-train-v1")
    train["kind"], more["kind"] = "original", "plain"
    both = pd.concat([train, more], ignore_index=True)
    dev = {"original": load("dev", 60, "dev-v1"), "plain": load("dev", 20, "plain-dev-v1")}
    chosen = {kind: {name: best(options, name) for name in ("1 scan", "2 rules", "3 LightGBM", "6 ")} for kind, options in choices.items()}
    embed, ready = {}, {}
    for name in {next(m for m in MODELS if m in c["6 "]) for c in chosen.values()}:
        embed[name] = Embedder(name)
        ready[name] = add_meaning(both, train_cases + more_cases, [dev["original"][1], dev["plain"][1]], embed[name])
    for kind, (cases, frame) in dev.items():
        old = json.loads(FILES[kind].read_text("utf-8")) if FILES[kind].exists() else {}
        out = {}
        if kind == "original":
            done = {c.id: investigate(c) for c in cases}
            out["scripted expert"] = summary(cases, {k: (v.submitted, v.questions) for k, v in done.items()})
        for key, label in (("1 scan", "1 scan"), ("2 rules", "2 rules"), ("3 LightGBM", "3 LightGBM"), ("6 ", "6 meaning matcher")):
            choice = chosen[kind][key]
            learn, test = both, frame
            if key == "6 ":
                model = next(m for m in MODELS if m in choice)
                learn, test = ready[model][0], ready[model][1 if kind == "original" else 2]
            if "both kinds" not in choice:
                learn = learn[learn["kind"] == kind].reset_index(drop=True)
            if key == "1 scan":
                rival = Scan().fit(learn)
            elif key == "2 rules":
                rival = Rules().fit(learn)
            elif key == "3 LightGBM":
                rival = Boosted().fit(learn, only=kind)
            else:
                rival = MeaningRules().fit(learn) if choice.startswith("6 rules") else MeaningBoosted(embed[model]).fit(learn, only=kind)
            out[label] = summary(cases, answers_from(test, rival.flag(test)))
            out[label] |= {"chosen": choice, "held_out_train_score": choices[kind][choice], "settings": getattr(rival, "settings", {"limit": getattr(rival, "limit", None)})}
            same = "" if label not in old else f"same as before: {abs(old[label]['score'] - out[label]['score']) < 1e-9}"
            print(f"{kind:9}{label:18} {out[label]['score']:.3f} [{out[label]['interval'][0]:.2f}, {out[label]['interval'][1]:.2f}] flip {out[label]['flip']['score']} ({choice}) {same} {time.time() - start:.0f}s", flush=True)
        for label, flags in (("flag nothing", np.zeros(len(frame), bool)), ("flag everything", np.ones(len(frame), bool))):
            out[label] = summary(cases, answers_from(frame, flags))
            print(f"{kind:9}{label:18} {out[label]['score']:.3f}")
        FILES[kind].write_text(json.dumps(out, indent=1, default=float) + "\n", encoding="utf-8", newline="\n")
