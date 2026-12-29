"""Rerun the thinking answers that the 2,500-token limit cut off, with a higher limit.

    python scripts/rerun_cutoffs.py check     3 finished cases per model: the answer must not change
    python scripts/rerun_cutoffs.py time      the first 3 cut-off cases per model
    python scripts/rerun_cutoffs.py run       all cut-off cases
    python scripts/rerun_cutoffs.py report    write results/llm_longer_limit.json

The first runs are never changed. Finished reruns are kept, so a stopped run goes on where it
left off. Exit code 3 means it paused for the battery, 5 that a finished answer changed.
"""

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from run_llm import FOLDER, KEEP_FREE, MODELS, PORT, RUNNER, free, read_runs, run_cases, start
from run_rivals import load, summary
from leakagent.llm import Server, all_evidence_prompt, one_shot, one_shot_prompt

OLD, NEW = 2500, 6480
SETTINGS = [("one-shot thinking", "original", ("1.7b", "4b", "8b")), ("one-shot thinking", "plain", ("1.7b", "4b", "8b")), ("all-evidence thinking", "original", ("4b", "8b"))]
SLICES = {"original": (60, "dev-v1"), "plain": (20, "plain-dev-v1")}


def folder(model):
    return FOLDER / "runs" / ("" if model == "1.7b" else model)


def jobs(model):
    """(cut off, finished) jobs per setting, in the fixed order of the first runs."""
    out = []
    for setting, slice_, models in SETTINGS:
        if model not in models:
            continue
        old = read_runs(folder(model) / f"{'plain-' if slice_ == 'plain' else ''}{setting.replace(' ', '-')}.jsonl")
        cases, _ = load("dev", *SLICES[slice_])
        order = [cases[i] for i in np.random.default_rng(0).permutation(len(cases)) if cases[i].id in old]
        made = [SimpleNamespace(id=f"{setting}/{slice_}/{c.id}", case=c, setting=setting, old=old[c.id]) for c in order]
        out.append(([j for j in made if j.old["tokens"]["answer"] >= OLD and j.old["submitted"] is None], [j for j in made if j.old["submitted"] is not None]))
    return out


def in_turn(lists):
    """One from each list, then the next from each, so that a few cases cover every setting."""
    return [group[i] for i in range(max(map(len, lists))) for group in lists if i < len(group)]


def play(model, todo, name):
    path = folder(model) / f"{name}-{NEW}.jsonl"
    done, begun = read_runs(path), time.time()

    def one(job):
        server, t = Server(f"http://127.0.0.1:{PORT}", True, NEW), time.time()
        result = one_shot(job.case, server, all_evidence_prompt if job.setting.startswith("all") else one_shot_prompt)
        return {**result, "seconds": round(time.time() - t, 1), "tokens": server.tokens}

    todo = [j for j in todo if j.id not in done]
    found, info = run_cases(todo, one, lambda: start(MODELS[model]["file"]), path, lambda: free() >= KEEP_FREE)
    if found:
        print(f"{model} {name}: {len(found)} new cases in {time.time() - begun:.0f} s, power {sorted(info['power'])}, slept {info['slept']}, answer tokens {[r.get('tokens', {}).get('answer') for r in found.values()]}", flush=True)
    if info["paused"] or len(found) < len(todo):
        print(f"{model} {name}: {len(todo) - len(found)} cases left")
        sys.exit(3 if info["paused"] else 1)
    return done | found


def check():
    changed = 0
    for model in MODELS:
        chosen = in_turn([finished for _, finished in jobs(model)])[:3]
        new = play(model, chosen, "check")
        for j in chosen:
            r = new[j.id]
            same = r["submitted"] is not None and set(r["submitted"]) == set(j.old["submitted"])
            changed += not same
            print(f"{model} {j.id}: {'same answer' if same else 'DIFFERENT'} | {j.old['submitted']} -> {r['submitted']} | tokens {j.old['tokens']['answer']} -> {r.get('tokens', {}).get('answer')}", flush=True)
    sys.exit(5 if changed else 0)


def report():
    out = {"old_limit": OLD, "new_limit": NEW, "models": {}}
    for model in MODELS:
        new = read_runs(folder(model) / f"rerun-{NEW}.jsonl")
        for (setting, slice_, _), (cut, finished) in zip([s for s in SETTINGS if model in s[2]], jobs(model)):
            assert all(j.id in new for j in cut), f"{model} {setting} {slice_} is not finished"
            answers = {j.case.id: (j.old["submitted"], 0) for j in finished} | {j.case.id: (new[j.id]["submitted"], 0) for j in cut}
            cases = [j.case for j in cut + finished]
            r = summary(cases, answers)
            still = [j for j in cut if new[j.id].get("tokens", {}).get("answer", 0) >= NEW]
            out["models"].setdefault(model, {}).setdefault(slice_, {})[setting] = {
                **r, "versions": {**MODELS[model], **RUNNER}, "no_answer": sum(a is None for a, _ in answers.values()), "rerun": len(cut), "rerun_finished": sum(new[j.id]["submitted"] is not None for j in cut),
                "still_cut_off": len(still), "server_errors": sum("error" in new[j.id] for j in cut), "rerun_score": float(np.mean([r["case_scores"][j.case.id] for j in cut])),
                "rerun_answer_tokens": [new[j.id].get("tokens", {}).get("answer") for j in cut]}
    Path("results/llm_longer_limit.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    what = sys.argv[1]
    if what in ("time", "run"):
        for m in MODELS:
            cases = in_turn([cut for cut, _ in jobs(m)])
            play(m, cases[:3] if what == "time" else cases, "rerun")
    else:
        {"check": check, "report": report}[what]()
