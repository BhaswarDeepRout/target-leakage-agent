"""Check the Kaggle pilot, and score the 500 thinking cases that ran on Kaggle.

    python scripts/kaggle_scores.py pilot FOLDER     do the two cards agree, and how long will all cases take?
    python scripts/kaggle_scores.py score FOLDER     write results/llm_kaggle.json

FOLDER holds the downloaded output of the Kaggle runs. It stays outside Git.
"""

import json
import sys
from pathlib import Path

from rerun_cutoffs import NEW, OLD, SETTINGS, jobs
from run_llm import MODELS
from run_rivals import summary
from leakagent.llm import read_answer

CARDS, CAP = 2, 10  # hours of Kaggle sessions, pilot included
FAILED_START = 0.02  # hours: the first pilot stopped after a minute, because the build did not find the driver library


def rows_of(folder, pattern):
    return [json.loads(line) for p in sorted(Path(folder).rglob(pattern)) for line in p.read_text("utf-8").splitlines()]


def pilot(folder):
    a, b = ({(r["model"], r["id"]): r for r in rows_of(folder, f"pilot-card{card}.jsonl")} for card in range(CARDS))
    report = json.loads(next(Path(folder).rglob("report_pilot.json")).read_text("utf-8"))
    same = lambda x, y: (x["thinking"], x["text"], x["tokens"], x["finish"]) == (y["thinking"], y["text"], y["tokens"], y["finish"])
    match = {f"{m} {i}": (m, i) in b and same(a[m, i], b[m, i]) for m, i in a}
    agree = len(a) == len(b) == 9 and all(match.values()) and all(r["thinking"] for r in a.values())
    speed, parts = {}, []
    for model in MODELS:
        runs = [r for card in (a, b) for (m, _), r in card.items() if m == model]
        speed[model] = sum(r["tokens"]["answer"] for r in runs) / sum(r["seconds"] for r in runs)
        for (setting, slice_, _), (cut, finished) in zip([s for s in SETTINGS if model in s[2]], jobs(model)):
            tokens = sum(j.old["tokens"]["answer"] for j in finished)
            parts.append({"model": model, "setting": setting, "slice": slice_, "cases": len(cut) + len(finished),
                          "session_hours": {k: (tokens + len(cut) * n) / speed[model] / 3600 / CARDS for k, n in (("low", OLD), ("middle", (OLD + NEW) / 2), ("high", NEW))}})
    used = report["session_seconds"] / 3600
    setup = (report["setup_seconds"] + sum(s["load_seconds"] for s in report["servers"])) / 3600
    total = {k: used + setup + sum(p["session_hours"][k] for p in parts) for k in ("low", "middle", "high")}
    out = {"cards_agree": agree, "word_for_word": match, "tokens_per_second": speed, "pilot_hours": used, "setup_hours_at_most": setup, "parts": parts, "total_hours_with_pilot": total,
           "go_ahead": agree and total["high"] <= CAP, "cards": report["cards"], "cuda": report["cuda"], "binary_version": report["binary_version"], "binary_sha256": report["binary_sha256"], "problems": report["problems"]}
    Path("results/kaggle_pilot.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(out, indent=1))


def score(folder):
    runs = {(r["model"], r["id"]): r for r in rows_of(folder, "all-card*.jsonl")}
    first = {(r["model"], r["id"]): r for r in rows_of(folder, "pilot-card0.jsonl")}
    reports = [json.loads(p.read_text("utf-8")) for p in sorted(Path(folder).rglob("report_*.json"))]
    out = {"versions": {"llama.cpp": "b13721 (CUDA), " + reports[0]["commit"], "cards": reports[0].get("cards"), "models": MODELS, "temperature": 0, "seed": 0, "context": 8192, "at_once_per_card": 1},
           "session_hours": {"failed start": FAILED_START, **{{"pilot": "pilot", "all": "all cases"}[r["mode"]]: r["session_seconds"] / 3600 for r in reports}}, "pilot_cases_repeated_word_for_word": sum((r["thinking"], r["text"]) == (runs[k]["thinking"], runs[k]["text"]) for k, r in first.items()), "models": {}}
    for model in MODELS:
        for (setting, slice_, _), (cut, finished) in zip([s for s in SETTINGS if model in s[2]], jobs(model)):
            chosen = cut + finished
            assert all((model, j.id) in runs for j in chosen), f"{model} {setting} {slice_} is not finished"
            part = out["models"].setdefault(model, {}).setdefault(slice_, {}).setdefault(setting, {})
            for limit in (NEW, OLD):
                answers = {}
                for j in chosen:
                    r = runs[model, j.id]
                    whole = r["finish"] == "stop" and r["tokens"]["answer"] <= limit
                    answers[j.case.id] = (read_answer(j.case, r["text"]) if whole else None, 0)
                cut_off = sum(runs[model, j.id]["tokens"]["answer"] > limit or runs[model, j.id]["finish"] == "length" for j in chosen)
                none = sum(a is None for a, _ in answers.values())
                part[str(limit)] = {**summary([j.case for j in chosen], answers), "cut_off": cut_off, "no_answer": none, "unreadable": none - cut_off}
            whole_run, long = part[str(NEW)], [j.case.id for j in chosen if runs[model, j.id]["tokens"]["answer"] > OLD]
            whole_run["long_score"] = sum(whole_run["case_scores"][i] for i in long) / len(long) if long else None
    Path("results/llm_kaggle.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    for model, slices in out["models"].items():
        for slice_, settings in slices.items():
            for setting, limits in settings.items():
                print(model, slice_, setting, {k: (round(r["score"], 3), "cut off", r["cut_off"], "unreadable", r["unreadable"]) for k, r in limits.items()})


if __name__ == "__main__":
    {"pilot": pilot, "score": score}[sys.argv[1]](sys.argv[2])
