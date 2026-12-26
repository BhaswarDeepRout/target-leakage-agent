"""Write results/RIVALS.md from the saved development results. No number is typed by hand."""

import json
from pathlib import Path

import numpy as np

from leakagent.score import interval


def read(name):
    path = Path("results") / name
    return json.loads(path.read_text("utf-8")) if path.exists() else {}


saved, llm, shortcuts, power = read("rivals_dev.json"), read("llm_dev.json"), read("shortcut_checks.json"), read("test_a_power.json")
rows = {"1 Scan": saved["1 scan"], "2 Rules": saved["2 rules"], "3 LightGBM": saved["3 LightGBM"]}
for label, key in (("4 Untrained model, one shot", "one-shot"), ("4 with thinking", "one-shot thinking"), ("5 Untrained model, agent", "agent"), ("5 with thinking", "agent thinking")):
    if key in llm:
        rows[label] = llm[key]
rows |= {"Scripted expert": saved["scripted expert"], "Flag nothing": saved["flag nothing"], "Flag everything": saved["flag everything"]}


def gap(a, b):
    """Difference on the same cases, with a 95% interval that resamples tables."""
    shared = [k for k in a["case_scores"] if k in b["case_scores"]]
    tables = {}
    for k in shared:
        tables.setdefault(k.split("-v1-")[1].rsplit("-", 2 if k.endswith(("early", "late")) else 1)[0], []).append(a["case_scores"][k] - b["case_scores"][k])
    means = {t: float(np.mean(v)) for t, v in tables.items()}
    return float(np.mean([a["case_scores"][k] - b["case_scores"][k] for k in shared])), interval(means)


full = {k: v for k, v in rows.items() if k[0] in "12345" and not v.get("sample")}
best = max(full, key=lambda k: full[k]["score"])
percent = lambda x: "-" if x is None else f"{x:.0%}"
flip = lambda r, kind: "-" if r.get("sample") else percent(r[kind]["score"])  # a sample holds almost no complete pairs
out = ["# Rivals on the development cases", "", "Written by `scripts/write_rivals_table.py`. 300 cases on 5 tables. Intervals are 95% and resample whole tables, so with 5 tables they are rough. "
       "The cases were read by an AI model, not by a person.", "",
       "| System | Cases | Case score | 95% interval | Leaks found | Honest accused | Questions | Flip score | Flip, planted | Flip, original |", "|---|---|---|---|---|---|---|---|---|---|"]
for name, r in rows.items():
    out.append(f"| {'**' + name + '**' if name == best else name} | {r['cases']}{' (sample)' if r.get('sample') else ''} | {r['score']:.3f} | {r['interval'][0]:.2f} to {r['interval'][1]:.2f} | {percent(r['leaks_found'])} | "
               f"{percent(r['honest_accused'])} | {'all' if name[0] in '123' else f'{r['questions']:.1f}'} | {flip(r, 'flip')} | {flip(r, 'flip_planted')} | {flip(r, 'flip_original')} |")
expert = rows["Scripted expert"]
out += ["", f"Best rival: **{best[2:]}**. Rivals 1 to 3 may look at every column without a question limit. Their settings were chosen on train tables only.", "",
        f"Flip scores rest on {expert['flip_planted']['columns']} planted columns in {expert['flip_planted']['tables']} tables and {expert['flip_original']['columns']} original columns in {expert['flip_original']['tables']} tables.", "",
        "## Difference from the best rival", "", "| System | Difference | 95% interval |", "|---|---|---|"]
for name, r in rows.items():
    if name != best and name[0] in "12345S":
        d, (low, high) = gap(r, full[best])
        out.append(f"| {name}{' (same sample)' if r.get('sample') else ''} | {d:+.3f} | {low:+.2f} to {high:+.2f} |")
if any(r.get("no_answer") for r in llm.values()):
    out += ["", "Model cases without an answer score 0: " + ", ".join(f"{k} {r['no_answer']} of {r['cases']}" for k, r in llm.items() if r["no_answer"]) + ". Some were cut off by the limit on answer length ("
            + ", ".join(f"{k} {r['answer_token_limit']} tokens" for k, r in llm.items()) + ")."]
compared = [(kind, llm[kind + " thinking"], llm[kind]) for kind in ("one-shot", "agent") if kind in llm and kind + " thinking" in llm]
if compared:
    out += ["", "## Does thinking help the untrained model?", "", f"The same {compared[0][1]['cases']} randomly chosen cases with thinking on and off. A flip needs both cases of a pair, and this sample holds too few complete pairs to score it.", "",
            "| System | Thinking off | Thinking on | Difference | 95% interval |", "|---|---|---|---|---|"]
    for kind, on, off in compared:
        d, (low, high) = gap(on, off)
        mean = lambda r: np.mean([r["case_scores"][k] for k in on["case_scores"]])
        out.append(f"| {kind} | {mean(off):.3f} | {mean(on):.3f} | {d:+.3f} | {low:+.2f} to {high:+.2f} |")
out += ["", "## Case score by table", "", "| System | " + " | ".join(sorted(expert["by_table"])) + " |", "|---|" + "---|" * len(expert["by_table"])]
out += [f"| {name} | " + " | ".join(f"{r['by_table'].get(t, float('nan')):.2f}" for t in sorted(expert["by_table"])) + " |" for name, r in rows.items() if name[0] in "12345"]
kinds = sorted(expert["leaks_found_by_kind"])
out += ["", "## Leaks found by kind", "", "| Kind | Columns | " + " | ".join(n for n in full) + " |", "|---|---|" + "---|" * len(full)]
out += [f"| {k} | {expert['leaks_found_by_kind'][k]['columns']} | " + " | ".join(percent(r["leaks_found_by_kind"][k]["found"]) for r in full.values()) + " |" for k in kinds]
out += ["", "## Shortcut checks", "", "| Check | AUC | Limit | Result |", "|---|---|---|---|"]
out += [f"| {k} | {v['auc']:.3f} | {'0.45 to 0.55' if 'goal' in k else 'at most 0.60'} | {'pass' if v['passed'] else 'FAIL'} |" for k, v in shortcuts.items()]
if power:
    out += ["", "## How big a lead locked test A can detect", "", f"Estimated from the spread between train and development tables, for {power['test_a_tables']} tables with {power['cases_per_table']} cases each. "
            "The lead is one whose 95% interval stays above zero in 8 of 10 repeats. The plan's limit is 0.15.", "", "| Comparison | Tables | Average difference | Spread between tables | Lead needed |", "|---|---|---|---|---|"]
    out += [f"| {k} | {v['tables']} | {v['mean_gap']:+.3f} | {v['spread_between_tables']:.3f} | {v['detectable_lead']:.2f} |" for k, v in power["comparisons"].items()]
    out += ["", "Language model rows rest on the 5 development tables only, and the thinking rows on a sample of about 8 cases per table, so those leads are rough. The trained agent's own spread is not known yet."]
    if power["comparisons"]["LightGBM minus rules"]["mean_gap"] > 0:
        out += ["", "**Rules are the best rival on the development tables, but LightGBM is ahead over all train and development tables**, each scored without having been fitted on. On test A the agent has to beat whichever is better there."]
Path("results/RIVALS.md").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
print("\n".join(out))
