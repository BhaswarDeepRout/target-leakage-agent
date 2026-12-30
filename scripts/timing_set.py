"""The timing set: is the same real column judged differently at two prediction moments?

    python scripts/timing_set.py check            build the pairs, run the shortcut checks, write results/timing_cases.json
    python scripts/timing_set.py bundle FOLDER    write the prompts for a private Kaggle dataset
    python scripts/timing_set.py rivals           rivals 1, 2, 3 and 6, each table by a version fitted without it
    python scripts/timing_set.py score FOLDER     score the Kaggle runs, write results/timing_scores.json

It is built from train tables and is not a test. The rules are in DECISIONS.md, rows of
30 December 2026 marked "timing set".
"""

import json
import pickle
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from run_rivals import CACHE, load
from leakagent.cases import LOUD, _json, fingerprint, tables
from leakagent.llm import one_shot_prompt, read_answer
from leakagent.plain import _draw, stages
from leakagent.rivals import Boosted, Rules, Scan, answers_from, frame_of
from leakagent.score import case_score, interval
from leakagent.shortcuts import GOAL, LIMITS, _model, style
from leakagent.stats import auc

SEED, DRAWS, KEEP, SHOWN = "plain-timing-v1", 40, 8, 2
MODELS, ANSWER_LIMITS = ("1.7b", "4b", "8b"), (6480, 2500)
read = lambda name: json.loads(Path("results", name).read_text("utf-8"))


def write(name, found):
    Path("results", name).write_text(json.dumps(found, indent=1, default=float) + "\n", encoding="utf-8", newline="\n")


# ---- the cases
def flipping_columns(name):
    """Real columns that are filled in between the first and the last moment of a table."""
    last = [m["last_stage"] for m in _json("configs/timeline_cards.json")[name]["moments"]]
    return [c for c, s in stages(name).items() if min(last) < s <= max(last) and c not in LOUD.get(name, [])]


def pairs_of(name):
    """The 8 kept pairs of one table, as (early, late), and their frame for the rivals."""
    import random

    card, stage, hidden = _json("configs/timeline_cards.json")[name], stages(name), set(LOUD.get(name, []))
    moments, can_flip = card["moments"], flipping_columns(name)
    later = [m for m in moments if any(s > m["last_stage"] and c not in hidden for c, s in stage.items())]
    options = [(a, b) for a in moments for b in moments if any(a["last_stage"] < stage[c] <= b["last_stage"] for c in can_flip)]
    pick, drawn = random.Random(f"{SEED}-{name}-mix"), []
    for i in range(DRAWS * 5):
        if len(drawn) == DRAWS or not options:
            break
        # The shares of the plain generator: 1 in 8 may show the outcome's own column, 40% leak in the late half too.
        pair, loud, wants = options[i % len(options)], pick.random() < 1 / 8, pick.random() < 0.4
        made = _draw(name, f"{SEED}-{name}-p{i}", pair, leaks=wants and (loud or pair[1] in later), flips=True, loud=loud, free=set(stage))
        if made:
            drawn.append(made)
    kept, shown, seen = [], Counter(), set()
    same = lambda made: (made[0].moment, made[1].moment, frozenset(c.name for c in made[0].columns))
    while drawn and len(kept) < KEEP:
        best = max(range(len(drawn)), key=lambda k: (sum(shown[f] < SHOWN for f in drawn[k][0].flips), same(drawn[k]) not in seen, -k))
        made = drawn.pop(best)
        kept.append(made)
        shown.update(made[0].flips)
        seen.add(same(made))
    cases = [c for made in kept for c in made]
    return cases, frame_of(cases) if cases else None


def timing_set():
    path = CACHE / f"{SEED}.pkl"
    if not path.exists():
        with ProcessPoolExecutor(6) as pool:
            parts = list(pool.map(pairs_of, tables("train")))
        path.write_bytes(pickle.dumps(([c for p in parts for c in p[0]], pd.concat([p[1] for p in parts if p[0]], ignore_index=True))))
    return pickle.loads(path.read_bytes())


# ---- the shortcut checks
def held_out(train, own, fit, probability):
    """Each table is judged by a model that did not see it, learning from other cases or from the timing set itself."""
    out = {}
    for label, source in (("trained_on_plain_training_cases", train), ("trained_inside_the_timing_set", own)):
        found = np.zeros(len(own))
        for name in own["table"].unique():
            test = (own["table"] == name).to_numpy()
            found[test] = probability(fit(source[source["table"] != name].reset_index(drop=True)), own[test])
        out[label] = round(auc(own["leak"].to_numpy(int), found), 4)
    return out | {"auc": max(out.values(), key=lambda a: abs(a - 0.5)), "columns": len(own)}


def shortcut_checks(cases, frame):
    train_cases, train = load("train", 200, "plain-train-v1")

    def flipping(f, some):
        keys = {(c.id, name) for c in some for name in c.flips}
        return f[[k in keys for k in zip(f["case"], f["column"])]].reset_index(drop=True)

    def blind(f):
        model = Boosted(leave_out=GOAL)
        model.model = _model().fit(model._matrix(f, fit=True), f["leak"])
        return model

    used = ["position", "name_length", "name_words", "note_length", "note_words", "capital", "full_stop", "colon", "bracket", "commas", "has_note", "has_log", "template"]
    found = {"without the goal, flipping columns": held_out(flipping(train, train_cases), flipping(frame, cases), blind, lambda m, f: m.probability(f)),
             "note style, position and name length": held_out(style(train_cases), style(cases), lambda f: _model().fit(f[used].astype(float), f["leak"]), lambda m, f: m.predict_proba(f[used].astype(float))[:, 1])}
    for name, r in found.items():
        low, high = LIMITS[name]
        r |= {"limit": [low, high], "passed": low <= r["auc"] <= high}
    return found


def check():
    cases, frame = timing_set()
    again = [c for name in tables("train") for c in pairs_of(name)[0]]
    by_table = defaultdict(dict)
    for name in dict.fromkeys(c.table for c in cases):
        early = [c for c in cases if c.table == name and c.half == "early"]
        shown = Counter(f for c in early for f in c.flips)
        by_table[name] = {"pairs": len(early), "different_sets": len({(c.moment, next(d.moment for d in cases if d.pair == c.pair and d.half == "late"), frozenset(x.name for x in c.columns)) for c in early}),
                          "columns_per_case": [min(len(c.columns) for c in early), max(len(c.columns) for c in early)], "can_flip": len(flipping_columns(name)), "flipping_columns": dict(shown.most_common())}
    training = {(c.table, c.moment, tuple(x.name for x in c.columns)) for c in load("train", 200, "plain-train-v1")[0]}
    checks = shortcut_checks(cases, frame)
    flips = {(t, f) for t, r in by_table.items() for f in r["flipping_columns"]}
    out = {"seed": SEED, "cases": len(cases), "pairs": len(cases) // 2, "tables": len(by_table), "different_flipping_columns": len(flips), "flips_scored": sum(sum(r["flipping_columns"].values()) for r in by_table.values()),
           "columns_shown_in_one_pair_only": sum(v < SHOWN for r in by_table.values() for v in r["flipping_columns"].values()), "late_halves_without_a_leak": sum(not c.answer for c in cases if c.half == "late"),
           "same_columns_order_and_moment_as_a_training_case": sum((c.table, c.moment, tuple(x.name for x in c.columns)) in training for c in cases),
           "sha256": fingerprint(cases), "sha256_built_again": fingerprint(again), "by_table": by_table, "checks": checks}
    out["go_ahead"] = all(r["passed"] for r in checks.values()) and len(by_table) >= 8 and len(flips) >= 30
    write("timing_cases.json", out)
    print(json.dumps(out, indent=1))


def bundle(folder):
    """One line per case and model: the messages the model gets. No answer key and no table row."""
    cases, folder, allowed = timing_set()[0], Path(folder), set(tables("train"))
    assert read("timing_cases.json")["go_ahead"] and all(c.table in allowed for c in cases)
    folder.mkdir(parents=True, exist_ok=True)
    rows = [{"model": m, "id": c.id, "pilot": False, "messages": one_shot_prompt(c)} for m in MODELS for c in cases]
    (folder / "cases.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8", newline="\n")
    print(len(rows), "rows,", (folder / "cases.jsonl").stat().st_size, "bytes")


# ---- scores
def summary(cases, answers):
    """`answers` maps a case id to the submitted columns, or None if there is no answer."""
    halves = defaultdict(dict)
    for c in cases:
        for name in c.flips:
            given = answers[c.id]
            halves[c.table, name, c.pair][c.half] = given is not None and (name in given) == (name in c.answer)
    columns = defaultdict(list)
    for (table, name, _), h in halves.items():
        columns[table, name].append((h["early"] and h["late"], h["early"], h["late"]))
    columns = {k: (len(v), *np.mean(v, axis=0)) for k, v in columns.items()}
    names = list(dict.fromkeys(t for t, _ in columns))
    by_table = {part: {t: float(np.mean([v[i] for (u, _), v in columns.items() if u == t])) for t in names} for i, part in ((1, "both"), (2, "early"), (3, "late"))}
    honest = [x.name in (answers[c.id] or []) for c in cases for x in c.columns if x.name not in c.answer]
    scores = {c.id: case_score(c.answer, answers[c.id]) for c in cases}
    return {"both_halves": float(np.mean(list(by_table["both"].values()))), "interval": interval(by_table["both"]), "early_half": float(np.mean(list(by_table["early"].values()))), "late_half": float(np.mean(list(by_table["late"].values()))),
            "honest_accused": float(np.mean(honest)), "case_score": float(np.mean(list(scores.values()))), "case_interval": interval({t: float(np.mean([scores[c.id] for c in cases if c.table == t])) for t in names}),
            "no_answer": sum(a is None for a in answers.values()), "by_table": by_table, "by_column": [{"table": t, "column": c, "pairs": v[0], "both": float(v[1]), "early": float(v[2]), "late": float(v[3])} for (t, c), v in columns.items()]}


def difference(a, b):
    """a minus b on the main number, with an interval that resamples tables."""
    by = {t: a["by_table"]["both"][t] - b["by_table"]["both"][t] for t in a["by_table"]["both"]}
    return {"difference": float(np.mean(list(by.values()))), "interval": interval(by), "by_table": by}


def rivals_for(job):
    """What each rival flags on one table, fitted on the plain training cases of the other tables."""
    from leakagent.meaning import Embedder, MeaningBoosted, MeaningRules, add_meaning

    name, chosen, sentence = job
    frame = timing_set()[1]
    frame = frame[frame["table"] == name].reset_index(drop=True)
    train_cases, train = load("train", 200, "plain-train-v1")
    train["kind"] = "plain"
    learn, embed = train[train["table"] != name].reset_index(drop=True), Embedder(sentence)
    other, own = add_meaning(learn, [c for c in train_cases if c.table != name], [frame], embed)
    meaning = MeaningRules().fit(other) if chosen["6 "].startswith("6 rules") else MeaningBoosted(embed).fit(other, only="plain")
    return name, {"1 scan": np.asarray(Scan().fit(learn).flag(frame), bool), "2 rules": np.asarray(Rules().fit(learn).flag(frame), bool),
                  "3 LightGBM": np.asarray(Boosted().fit(learn, only="plain").flag(frame), bool), "6 ": np.asarray(meaning.flag(own), bool)}


def rivals():
    from leakagent.meaning import MODELS as SENTENCES

    cases, frame = timing_set()
    options = read("rival_choices.json")["plain"]
    chosen = {label: max((k for k in options if k.startswith(label)), key=options.get) for label in ("1 scan", "2 rules", "3 LightGBM", "6 ")}
    assert all(k.endswith("plain only") for k in chosen.values()), chosen  # so the original cases are not needed
    sentence = next(m for m in SENTENCES if m in chosen["6 "])
    flags = {k: pd.Series(False, index=frame.index) for k in chosen}
    with ProcessPoolExecutor(3) as pool:
        for name, found in pool.map(rivals_for, [(n, chosen, sentence) for n in frame["table"].unique()]):
            for key, flag in found.items():
                flags[key][(frame["table"] == name).to_numpy()] = flag
            print("done", name, flush=True)
    out = {"chosen": chosen, "rivals": {}}
    for key, flag in {**flags, "flag nothing": np.zeros(len(frame), bool), "flag everything": np.ones(len(frame), bool)}.items():
        label = "6 meaning matcher" if key == "6 " else key
        out["rivals"][label] = summary(cases, {k: v[0] for k, v in answers_from(frame, flag).items()})
        print(label, {k: out["rivals"][label][k] for k in ("both_halves", "interval", "early_half", "late_half", "honest_accused", "case_score")})
    write("timing_rivals.json", out)


def score(folder):
    cases = timing_set()[0]
    runs = {(r["model"], r["id"]): r for p in sorted(Path(folder).rglob("all-card*.jsonl")) for r in map(json.loads, p.read_text("utf-8").splitlines())}
    reports = [json.loads(p.read_text("utf-8")) for p in sorted(Path(folder).rglob("report_all.json"))]
    out = {"session_hours": [r["session_seconds"] / 3600 for r in reports], "cards": reports[0]["cards"], "binary_sha256": reports[0]["binary_sha256"], "commit": reports[0]["commit"], "problems": [p for r in reports for p in r["problems"]], "models": {}}
    for m in MODELS:
        part = out["models"][m] = {}
        for limit in ANSWER_LIMITS:
            whole = {c.id: (r := runs[m, c.id])["finish"] == "stop" and r["tokens"]["answer"] <= limit for c in cases}
            answers = {c.id: read_answer(c, runs[m, c.id]["text"]) if whole[c.id] else None for c in cases}
            part[str(limit)] = {**summary(cases, answers), "cut_off": sum(not w for w in whole.values()), "unreadable": sum(whole[i] and a is None for i, a in answers.items())}
        part["less_room_than_the_limit"] = sum(runs[m, c.id]["tokens"]["prompt"] + ANSWER_LIMITS[0] > 8192 for c in cases)
    out["4B minus 8B"] = {str(k): difference(out["models"]["4b"][str(k)], out["models"]["8b"][str(k)]) for k in ANSWER_LIMITS}
    best = {k: v for k, v in read("timing_rivals.json")["rivals"].items() if k[0] in "1236"}
    out["minus_each_rival"] = {m: {k: difference(out["models"][m]["6480"], v) for k, v in best.items()} for m in MODELS}
    write("timing_scores.json", out)
    for m in MODELS:
        for k in map(str, ANSWER_LIMITS):
            print(m, k, {x: v for x, v in out["models"][m][k].items() if x not in ("by_table", "by_column")})
    print({k: (v["difference"], v["interval"]) for k, v in out["4B minus 8B"].items()})


if __name__ == "__main__":
    {"check": check, "bundle": bundle, "rivals": rivals, "score": score}[sys.argv[1]](*sys.argv[2:])
