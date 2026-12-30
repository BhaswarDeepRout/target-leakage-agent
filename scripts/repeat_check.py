"""Do the same 9 cases give the same answers again, at the 2,500-token limit?

    python scripts/repeat_check.py run        A once (4 slots), then B twice (one at a time)
    python scripts/repeat_check.py report     compare, and write results/repeat_check.json

Finished cases are kept, so a stopped run goes on where it left off. Exit code 3 means it
paused for the battery.
"""

import json
import sys
import time
from pathlib import Path

from rerun_cutoffs import NEW, OLD, SETTINGS, folder, in_turn, jobs
from run_llm import KEEP_FREE, MODELS, PORT, free, read_runs, run_cases, start
from leakagent.llm import Server, all_evidence_prompt, one_shot, one_shot_prompt

RUNS = {"A": 4, "B1": 1, "B2": 1}  # server slots


def chosen(model):
    """The cases of the first check: finished ones, in the fixed order, in turn from each setting."""
    return in_turn([finished for _, finished in jobs(model)])[:3]


def run():
    for name, slots in RUNS.items():
        for model in MODELS:
            path = folder(model) / f"repeat-{name}.jsonl"
            done = read_runs(path)
            todo = [j for j in chosen(model) if j.id not in done]
            if not todo:
                continue

            def play(job):
                server, t = Server(f"http://127.0.0.1:{PORT}", True, OLD, cache=slots > 1), time.time()
                result = one_shot(job.case, server, all_evidence_prompt if job.setting.startswith("all") else one_shot_prompt)
                return {**result, "thinking": server.reply["choices"][0]["message"].get("reasoning_content"), "seconds": round(time.time() - t, 1), "tokens": server.tokens, "timings": server.reply.get("timings")}

            begun = time.time()
            found, info = run_cases(todo, play, lambda: start(MODELS[model]["file"], slots, slots > 1), path, lambda: free() >= KEEP_FREE, at_once=slots)
            print(f"{time.strftime('%H:%M')} {name} {model}: {len(found)} of {len(todo)} cases in {time.time() - begun:.0f} s, power {sorted(info['power'])}, slept {info['slept']}, tokens {[r.get('tokens', {}).get('answer') for r in found.values()]}", flush=True)
            if len(found) < len(todo):
                sys.exit(3 if info["paused"] else 1)


def estimate():
    """Hours for all thinking cases one at a time with the higher limit, from the speed of the B runs.

    Finished answers count with their saved length. Answers cut off at 2,500 tokens must run
    longer: low is 2,500, middle is halfway to the new limit, high is the new limit."""
    out = []
    for model in MODELS:
        b = [r for name in ("B1", "B2") for r in read_runs(folder(model) / f"repeat-{name}.jsonl").values()]
        speed = sum(r["tokens"]["answer"] for r in b) / sum(r["seconds"] for r in b)
        for (setting, slice_, _), (cut, finished) in zip([s for s in SETTINGS if model in s[2]], jobs(model)):
            tokens = sum(j.old["tokens"]["answer"] for j in finished)
            hours = {name: round((tokens + len(cut) * each) / speed / 3600, 2) for name, each in (("low", OLD), ("middle", (OLD + NEW) / 2), ("high", NEW))}
            out.append({"model": model, "setting": setting, "slice": slice_, "cases": len(cut) + len(finished), "cut_off_before": len(cut), "tokens_per_second": round(speed, 2), "hours": hours})
    return out


def report():
    rows = []
    for model in MODELS:
        a, b1, b2 = (read_runs(folder(model) / f"repeat-{name}.jsonl") for name in RUNS)
        for j in chosen(model):
            x, y, z, old = a[j.id], b1[j.id], b2[j.id], j.old
            assert all(isinstance(r.get("thinking"), str) and r["thinking"] for r in (x, y, z)), "the thinking was not saved"
            rows.append({"model": model, "case": j.id, "submitted": {"saved": old["submitted"], "A": x["submitted"], "B1": y["submitted"], "B2": z["submitted"]},
                         "answer_tokens": {"saved": old["tokens"]["answer"], "A": x["tokens"]["answer"], "B1": y["tokens"]["answer"], "B2": z["tokens"]["answer"]},
                         "seconds": {"A": x["seconds"], "B1": y["seconds"], "B2": z["seconds"]},
                         "A_same_final_text": x["text"] == old["text"], "A_same_answer": x["submitted"] == old["submitted"],
                         "B_same_full_text": (y["thinking"], y["text"]) == (z["thinking"], z["text"]), "B_same_answer": y["submitted"] == z["submitted"]})
    repeats = all(r["B_same_full_text"] and r["B_same_answer"] for r in rows)
    out = {"limit": OLD, "cases": rows, "B_repeats_exactly": repeats, "rule_picks": "one at a time" if repeats else "4 at once, 3 full runs per score"}
    if repeats:
        out["estimate_for_the_higher_limit"] = estimate()
    Path("results/repeat_check.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    {"run": run, "report": report}[sys.argv[1]]()
