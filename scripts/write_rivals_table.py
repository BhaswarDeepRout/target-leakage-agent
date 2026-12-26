"""Write results/RIVALS.md from the saved development results. No number is typed by hand.

The original cases and the plain cases each get their own part. They are never averaged.
"""

import json
from pathlib import Path

import numpy as np

from leakagent.score import interval

percent = lambda x: "-" if x is None else f"{x:.0%}"
MODELS = (("4 Untrained model, one shot", "one-shot"), ("4 with thinking", "one-shot thinking"), ("5 Untrained model, agent", "agent"), ("5 with thinking", "agent thinking"))


def read(name):
    path = Path("results") / name
    return json.loads(path.read_text("utf-8")) if path.exists() else {}


def flip(r, kind):
    return "-" if r.get("sample") else percent(r[kind]["score"])  # a sample holds almost no complete pairs


def table_of(id_):
    return id_.split("-v1-")[1].rsplit("-", 2 if id_.endswith(("early", "late")) else 1)[0]


def gap(a, b):
    """Difference on the same cases, with a 95% interval that resamples tables."""
    shared, tables = [k for k in a["case_scores"] if k in b["case_scores"]], {}
    for k in shared:
        tables.setdefault(table_of(k), []).append(a["case_scores"][k] - b["case_scores"][k])
    return float(np.mean([a["case_scores"][k] - b["case_scores"][k] for k in shared])), interval({t: float(np.mean(v)) for t, v in tables.items()})


def part(title, about, saved, llm):
    """One slice: the main table, the differences, the scores by table and the thinking sample."""
    rows = {"1 Scan": saved["1 scan"], "2 Rules": saved["2 rules"], "3 LightGBM": saved["3 LightGBM"]} | {label: llm[key] for label, key in MODELS if key in llm}
    if "6 meaning matcher" in saved:
        rows["6 Meaning matcher"] = saved["6 meaning matcher"]
    if "scripted expert" in saved:
        rows["Scripted expert"] = saved["scripted expert"]
    rows |= {"Flag nothing": saved["flag nothing"], "Flag everything": saved["flag everything"]}
    full = {k: v for k, v in rows.items() if k[0] in "123456" and not v.get("sample")}
    best, any_row = max(full, key=lambda k: full[k]["score"]), saved["flag nothing"]
    out = [f"## {title}", "", about, "", "| System | Cases | Case score | 95% interval | Leaks found | Honest accused | Questions | Flip score | Flip, planted | Flip, original |", "|---|---|---|---|---|---|---|---|---|---|"]
    for name, r in rows.items():
        out.append(f"| {'**' + name + '**' if name == best else name} | {r['cases']}{' (sample)' if r.get('sample') else ''} | {r['score']:.3f} | {r['interval'][0]:.2f} to {r['interval'][1]:.2f} | {percent(r['leaks_found'])} | "
                   f"{percent(r['honest_accused'])} | {'all' if name[0] in '1236' else f'{r['questions']:.1f}'} | {flip(r, 'flip')} | {flip(r, 'flip_planted')} | {flip(r, 'flip_original')} |")
    out += ["", f"Best rival on this slice: **{best[2:]}**. Rivals 1, 2, 3 and 6 may look at every column without a question limit. They were fitted and chosen on train tables only.", ""]
    planted, original = any_row["flip_planted"], any_row["flip_original"]
    out.append((f"Flip scores rest on {planted['columns']} planted columns in {planted['tables']} tables and " if planted["columns"] else "Flip scores rest on ") + f"{original['columns']} original columns in {original['tables']} tables"
               + (", counted once for each pair they appear in." if not planted["columns"] else "."))
    missing = {k: r for k, r in llm.items() if r.get("no_answer")}
    if missing:
        out += ["", "Model cases without an answer score 0: " + ", ".join(f"{k} {r['no_answer']} of {r['cases']}" for k, r in missing.items()) + ". Some were cut off by the limit on answer length ("
                + ", ".join(f"{k} {r['answer_token_limit']} tokens" for k, r in llm.items()) + ")."]
    out += ["", "### Difference from the best rival", "", "| System | Difference | 95% interval |", "|---|---|---|"]
    for name, r in rows.items():
        if name != best and name[0] in "123456S":
            d, (low, high) = gap(r, full[best])
            out.append(f"| {name}{' (same sample)' if r.get('sample') else ''} | {d:+.3f} | {low:+.2f} to {high:+.2f} |")
    compared = [(kind, llm[kind + " thinking"], llm[kind]) for kind in ("one-shot", "agent") if kind in llm and kind + " thinking" in llm]
    if compared:
        out += ["", "### Does thinking help the untrained model?", "", "The same cases with thinking on and off. Samples were drawn at random. A flip needs both cases of a pair, and the 40-case samples hold too few complete pairs to score it.", "",
                "| System | Cases | Thinking off | Thinking on | Difference | 95% interval |", "|---|---|---|---|---|---|"]
        for kind, on, off in compared:
            d, (low, high) = gap(on, off)
            mean = lambda r: np.mean([r["case_scores"][k] for k in on["case_scores"]])
            out.append(f"| {kind} | {on['cases']} | {mean(off):.3f} | {mean(on):.3f} | {d:+.3f} | {low:+.2f} to {high:+.2f} |")
    names = sorted(any_row["by_table"])
    out += ["", "### Case score by table", "", "| System | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    out += [f"| {name} | " + " | ".join(f"{r['by_table'].get(t, float('nan')):.2f}" for t in names) + " |" for name, r in rows.items() if name[0] in "123456" or name == "Flag nothing"]
    kinds = any_row["leaks_found_by_kind"]
    out += ["", "### Leaks found by kind", "", "| Kind | Columns | " + " | ".join(full) + " |", "|---|---|" + "---|" * len(full)]
    out += [f"| {k} | {kinds[k]['columns']} | " + " | ".join(percent(r["leaks_found_by_kind"][k]["found"]) for r in full.values()) + " |" for k in sorted(kinds)]
    return out + [""]


def checks(found):
    out = ["| Check | AUC | Limit | Result |", "|---|---|---|---|"]
    for k, v in found.items():
        out.append(f"| {k} | does not apply | - | {v['why']} |" if v.get("applies") is False else f"| {k} | {v['auc']:.3f} | {'0.45 to 0.55' if 'goal' in k else 'at most 0.60'} | {'pass' if v['passed'] else '**fail**'} |")
    return out


stats, plain_checks, power, choices = read("plain_cases.json"), read("shortcut_checks_plain.json"), read("test_a_power.json"), read("rival_choices.json")
out = ["# Rivals on the development cases", "", "Written by `scripts/write_rivals_table.py`. The two kinds of case are scored apart and never averaged. Intervals are 95% and resample whole tables, so with 5 tables they are rough. "
       "The cases were read by an AI model, not by a person.", ""]
out += part("Original cases", "300 cases on 5 tables, with planted columns, notes about timing and logs.", read("rivals_dev.json"), read("llm_dev.json"))
if stats:
    dev, train = stats["development"], stats["training"]
    out += part("Plain cases", f"{dev['cases']} cases on {dev['tables']} tables. Real columns and published notes only, with no log and no added timing. {dev['share_with_no_leak']:.0%} have no leak. "
                f"They show {dev['different_real_columns']} different real columns. The scripted expert cannot solve these from its phrase bank, so it has no row.", read("rivals_plain.json"), read("llm_plain.json"))
    out += ["### Real columns in the plain training cases", "", f"{train['cases']} training cases use {train['different_real_columns']} different real columns from {train['tables']} tables. No column appears more than {train['most_uses_of_one_column']} times (the cap is {stats['cap']}), and the average is {train['average_uses']}. "
            f"{train['columns_seen_as_both']} columns are honest in some cases and leaking in others, {train['columns_seen_only_honest']} are always honest and {train['columns_seen_only_leaking']} always leak.", ""]
out += ["## Shortcut checks", "", "Original cases:", ""] + checks(read("shortcut_checks.json"))
if plain_checks:
    style, length = plain_checks["note style, position and name length"], plain_checks["note style, position and name length"]["average_note_length"]
    goal = plain_checks["without the goal, flipping columns"]
    out += ["", "Plain cases:", ""] + checks(plain_checks)
    out += ["", f"On plain cases the style check gives {style['trained_on_train']:.3f} when it learns from train tables and {style['trained_inside_development']:.3f} when it learns from the other development tables. The published notes of leaking columns are longer in development "
            f"({length['development']['leaking']:.0f} against {length['development']['honest']:.0f} characters) but not in train ({length['train']['leaking']:.0f} against {length['train']['honest']:.0f}). So nothing trained on train tables can use it there, and real notes cannot be reworded.",
            "", f"The check without the goal rests on only {goal['different_columns']} different columns in {goal['tables']} tables, so it says little."]
if choices:
    out += ["", "## How the rivals were chosen", "", "Average case score on train tables that each rival was not fitted on. The highest version of each rival is used.", "", "| Cases | Version | Held-out train score |", "|---|---|---|"]
    out += [f"| {kind} | {name} | {score:.3f} |" for kind, options in choices.items() for name, score in options.items()]
if power:
    out += ["", "## How big a lead locked test A can detect", "", f"For the original kind of case, estimated from the spread between train and development tables, for {power['test_a_tables']} tables with {power['cases_per_table']} cases each. "
            "The lead is one whose 95% interval stays above zero in 8 of 10 repeats. The plan's limit is 0.15.", "", "| Comparison | Tables | Average difference | Spread between tables | Lead needed |", "|---|---|---|---|---|"]
    out += [f"| {k} | {v['tables']} | {v['mean_gap']:+.3f} | {v['spread_between_tables']:.3f} | {v['detectable_lead']:.2f} |" for k, v in power["comparisons"].items()]
    out += ["", "Language model rows rest on the 5 development tables only, and the thinking rows on a sample of about 8 original cases per table, so those leads are rough. The trained agent's own spread is not known yet.",
            "", "On test A the agent has to beat every rival, not only the one that is best on development."]
Path("results/RIVALS.md").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
print("\n".join(out))
