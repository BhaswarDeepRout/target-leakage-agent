"""Turn the Milestone 3 training test into a GPU budget. Writes results/GPU_BUDGET.md.

    python scripts/write_gpu_budget.py FOLDER_WITH_THE_TWO_KAGGLE_REPORTS

The folder is only needed once: the reports are kept in results/training_test.json.
Everything that was assumed and not measured is listed in the output.
"""

import json
import sys
from pathlib import Path

SAVED = Path("results/training_test.json")
CARDS, EPOCHS, SETTINGS = 1.8, 3, 2  # assumed: two T4s do the work of 1.8, three passes over the examples, two settings tried
RL_CAP, HARD_CAP = 10, 20  # hours, from the plan

if len(sys.argv) > 1:
    folder = Path(sys.argv[1])
    saved = {mode: json.loads(next(folder.rglob(f"report_{mode}.json")).read_text("utf-8")) for mode in ("train", "reload")}
    texts = {(name, mode): json.loads(next(folder.rglob(f"answers_{name}_{mode}.json")).read_text("utf-8")) for name in ("sft", "grpo") for mode in ("train", "reload")}
    saved["reload_check"] = {name: {"cases": len(texts[name, "train"]), "cases_with_identical_words": sum(a == b for a, b in zip(texts[name, "train"], texts[name, "reload"])),
                                    "cases_with_the_same_answer": sum(a["submitted"] == b["submitted"] for a, b in zip(texts[name, "train"], texts[name, "reload"])),
                                    "identical": texts[name, "train"] == texts[name, "reload"]} for name in ("sft", "grpo")}
    SAVED.write_text(json.dumps(saved, indent=1) + "\n", encoding="utf-8", newline="\n")

saved, plain = json.loads(SAVED.read_text("utf-8")), json.loads(Path("results/plain_cases.json").read_text("utf-8"))["training"]["cases"]
train, reload, check = saved["train"], saved["reload"], saved["reload_check"]
sft, rl = train["worked_examples"], train["reinforcement"]
steps, tries = rl["seconds_of_each_step"], rl["cases_per_step"] * rl["tries_per_case"]
usual, average = sorted(steps)[len(steps) // 2 - 1], sum(steps) / len(steps)
examples = round(plain / 0.4)
learn = examples * EPOCHS / sft["examples_per_minute"] / 60 / CARDS
each = train["score_sft"]["seconds_per_case"]
dev_hours = 400 * each / 3600 / CARDS
parts = sum(len(p) for p in json.loads(Path("configs/test_b_parts.json").read_text("utf-8")).values() if isinstance(p, list))
exam = 11 * 36 + 11 * 10 + 2 * parts
exam_hours = exam * each / 3600 / CARDS
scoring = json.loads(Path("results/llm_kaggle.json").read_text("utf-8"))["session_hours"] if Path("results/llm_kaggle.json").exists() else {}
used = (train["total_seconds"] + reload["total_seconds"]) / 3600
m4 = SETTINGS * (learn + dev_hours)
m6 = 2 * exam_hours
row = lambda *cells: "| " + " | ".join(str(c) for c in cells) + " |"
out = ["# Training test and GPU budget", "", "Written by `scripts/write_gpu_budget.py` from `results/training_test.json`.", "", "## What was measured", "",
       f"One {train['gpu']} card with {train['gpu_memory_gb']} GB, `{train['model']}` at revision `{train['revision'][:12]}`, LoRA in fp32 on fp16 weights. "
       + ", ".join(f"{k} {v}" for k, v in train["versions"].items()) + ". Both kinds of case were used, 40% of them plain.", "",
       "| | Worked examples | Reinforcement learning |", "|---|---|---|",
       row("Steps", sft["steps"], rl["steps"]), row("One step", f"{sft['batch']} examples", f"{rl['cases_per_step']} cases, {rl['tries_per_case']} tries each"),
       row("Time for a step", f"{sft['seconds_per_step']:.1f} s", f"{usual:.0f} s usual, {max(steps):.0f} s slowest"), row("Speed", f"{sft['examples_per_minute']:.0f} examples a minute", f"{60 * tries / usual:.1f} investigations a minute"),
       row("Peak memory", f"{sft['peak_memory_gb']:.1f} GB", f"{rl['peak_memory_gb']:.1f} GB"), row("NaN or infinite weights", *("none" if x["all_weights_finite"] else "**found**" for x in (sft, rl))),
       row("Loss, first to last", f"{sft['losses'][0]:.2f} to {sft['losses'][-1]:.2f}", "not meaningful over so few steps"), "",
       f"Scoring takes {each:.0f} s per case. The {train['score_sft']['cases']} development cases scored {train['score_sft']['score_original']:.2f} on original and {train['score_sft']['score_plain']:.2f} on plain cases after {sft['steps']} steps. That only shows that the machinery works. It is not a result.", "",
       "## Save, reload and score in a new session", "", "| Model | Cases | Every word identical | Same answer |", "|---|---|---|---|"]
out += [row({"sft": "after worked examples", "grpo": "after reinforcement learning"}[k], v["cases"], v["cases_with_identical_words"], v["cases_with_the_same_answer"]) for k, v in check.items()]
timing = json.loads(Path("results/timing_scores.json").read_text("utf-8"))["session_hours"] if Path("results/timing_scores.json").exists() else []
spent = {"3: training test": (used, "two sessions")}
if scoring:
    spent["Untrained models, 500 thinking cases"] = (sum(scoring.values()), ", ".join(f"{k} {v:.2f} h" for k, v in scoring.items()) + ". Approved apart, up to 10 h")
if timing:
    spent["Untrained models, timing set"] = (sum(timing), "528 answers, 3 models. Approved apart, up to 4 h")
done, planned = sum(h for h, _ in spent.values()), m4 + RL_CAP + m6
out += ["", "## Hours used so far", "", "Kaggle counts the hours of a session, which has two T4 cards.", "", "| What | Hours used | How |", "|---|---|---|",
        *(row(k, f"{h:.2f}", how) for k, (h, how) in spent.items()), row("**Used so far**", f"**{done:.2f}**", ""), "",
        "## Hours planned for the training route", "", "None of these hours has been used. Training is on hold.", "", "| Milestone | Hours planned | How |", "|---|---|---|",
        row("4: worked examples", f"{m4:.1f}", f"{SETTINGS} settings, each {examples:,} examples x {EPOCHS} passes ({learn:.1f} h) and 400 development cases ({dev_hours:.1f} h)"),
        row("5: reinforcement learning", f"up to {RL_CAP}", f"about {RL_CAP * 3600 / usual * CARDS * tries:,.0f} investigations at the usual speed, {RL_CAP * 3600 / average * CARDS * tries:,.0f} if slow steps stay as common as in the test"),
        row("6: locked tests", f"{m6:.1f} or more", f"{exam} cases for the final model and the Milestone 4 model. Qwen3-8B on these cases is not planned in and comes on top. The untrained rivals can run on the laptop"),
        row("**Planned**", f"**about {planned:.1f}**", ""), "",
        "## Does the plan fit?", "",
        f"**{'No. The plan no longer fits' if done + planned > HARD_CAP else 'Yes. The plan fits'} the {HARD_CAP}-hour cap.** {done:.1f} hours are used and about {planned:.1f} are planned, which makes about {done + planned:.0f}. "
        f"Under the cap, {HARD_CAP - done:.1f} hours are left" + (f", about {done + planned - HARD_CAP:.0f} too few. Before any training starts, the plan has to shrink or the cap has to change." if done + planned > HARD_CAP else "."), "",
        "## Assumed, not measured", "", f"- Two cards do the work of {CARDS}. The test used one.", f"- {EPOCHS} passes over the worked examples and {SETTINGS} settings.",
        f"- {examples:,} worked examples: the cap allows {plain} plain ones, and they should be about 40%.", "- The time Kaggle needs to start a session and install packages is not included."]
Path("results/GPU_BUDGET.md").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
print("\n".join(out))
