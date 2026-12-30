"""Write results/TIMING.md from the saved results of the timing set.

Reads timing_cases.json, timing_rivals.json, timing_scores.json and, once wrong pairs have
been read, timing_causes.json. The rules are in DECISIONS.md, rows marked "timing set".
"""

import json
from collections import Counter
from pathlib import Path
from statistics import mean

read = lambda name: json.loads(Path("results", name).read_text("utf-8"))
NAMES = {"4b": "Qwen3-4B (4-bit)", "8b": "Qwen3-8B (4-bit)", "1.7b": "Qwen3-1.7B (8-bit)"}
row = lambda *cells: "| " + " | ".join(map(str, cells)) + " |"
rule = lambda n: "|" + "---|" * n
share = lambda x: f"{x:.0%}"
span = lambda i: f"{i[0]:.2f} to {i[1]:.2f}"
signed = lambda d: f"{d['difference']:+.3f} ({d['interval'][0]:+.2f} to {d['interval'][1]:+.2f})"


def main():
    cases, rivals, scores = read("timing_cases.json"), read("timing_rivals.json")["rivals"], read("timing_scores.json")
    models, tables = scores["models"], list(cases["by_table"])
    without = lambda m: mean(v for t, v in models[m]["6480"]["by_table"]["both"].items() if t != "montgomery_housing")
    everyone = [(NAMES[m], models[m]["6480"]) for m in NAMES] + list(rivals.items())
    out = ["# The timing set", "",
           "**Do untrained models notice when the same real column is honest at one prediction moment and a leak at another?**", "",
           "Written by `scripts/write_timing.py`. The rules were fixed in `DECISIONS.md` before any case was built. This is not a test: it is built from the train tables, and nothing was trained. Tests A and B were not opened.", "",
           f"{cases['pairs']} pairs ({cases['cases']} cases) from {cases['tables']} tables, with {cases['different_flipping_columns']} different real columns that flip. Both halves of a pair have the same columns and notes. Only the prediction moment differs.", "",
           "## The answer", "",
           f"**Often, but not reliably.** 8B is right in both halves for {models['8b']['6480']['both_halves']:.0%} of the flipping columns and 4B for {models['4b']['6480']['both_halves']:.0%}. The best rival gets {max(r['both_halves'] for r in rivals.values()):.0%}, and guessing at random at most 25%. "
           f"Development hinted that 4B is better than 8B. This set does not confirm it: 4B minus 8B is {signed(scores['4B minus 8B']['6480'])}, and the interval includes 0. The models miss real leaks in the early half more often than they accuse honest columns in the late half.", "",
           "## Main number", "",
           "The share of flipping columns that are right in **both** halves, averaged over pairs, then columns, then tables. Intervals are 95% and resample whole tables. Answering the same way in both halves scores 0, and guessing at random scores at most 25%.", "",
           row("Who", "Right in both halves", "95% interval", "Right early (a leak)", "Right late (honest)", "Honest columns accused", "Case score", "Cut off"), rule(8)]
    for name, r in everyone:
        out.append(row(name, f"**{r['both_halves']:.3f}**", span(r["interval"]), share(r["early_half"]), share(r["late_half"]), share(r["honest_accused"]), f"{r['case_score']:.3f}", f"{r['cut_off']} of {cases['cases']}" if "cut_off" in r else "-"))
    out += ["", "Models answer once from the names and notes, with thinking on and up to 6,480 tokens. Rivals are fitted without the table they are scored on.", "",
            "## 4B minus 8B", "", row("Token limit", "Difference (95% interval)", "Tables where 4B leads", "Tables where 8B leads", "Equal"), rule(5)]
    for k, label in (("6480", "6,480"), ("2500", "2,500")):
        d = scores["4B minus 8B"][k]
        v = [round(x, 9) for x in d["by_table"].values()]
        out.append(row(label, signed(d), sum(x > 0 for x in v), sum(x < 0 for x in v), sum(x == 0 for x in v)))
    out += ["", "## Models minus each rival, 6,480 tokens", "", row("Model", *scores["minus_each_rival"]["4b"]), rule(1 + len(scores["minus_each_rival"]["4b"]))]
    out += [row(NAMES[m], *map(signed, scores["minus_each_rival"][m].values())) for m in NAMES]
    out += ["", "## What the limit changes", "", "The same runs. At 2,500 tokens, a longer answer counts as no answer.", "", row("Model", "Limit", "Right in both halves", "95% interval", "Case score", "Cut off", "Unreadable"), rule(7)]
    for m in NAMES:
        out += [row(NAMES[m], label, f"{(r := models[m][k])['both_halves']:.3f}", span(r["interval"]), f"{r['case_score']:.3f}", r["cut_off"], r["unreadable"]) for k, label in (("6480", "6,480"), ("2500", "2,500"))]
    short = [name.split(" (")[0] for name, _ in everyone if not name.startswith("flag")]
    chosen = [r for name, r in everyone if not name.startswith("flag")]
    out += ["", "## By table: right in both halves", "", row("Table", "Pairs", "Flipping columns", *short), rule(3 + len(short))]
    out += [row(t, cases["by_table"][t]["pairs"], len(cases["by_table"][t]["flipping_columns"]), *(f"{r['by_table']['both'][t]:.2f}" for r in chosen)) for t in tables]
    out += ["", "## By column: right in both halves", "", "In brackets: right in the early half, where it is a leak, and in the late half, where it is honest.", "", row("Table", "Column", "Pairs", *(NAMES[m].split(" (")[0] for m in NAMES)), rule(6)]
    parts = [{(c["table"], c["column"]): c for c in models[m]["6480"]["by_column"]} for m in NAMES]
    out += [row(t, f"`{c}`", parts[0][t, c]["pairs"], *(f"{p[t, c]['both']:.2f} ({p[t, c]['early']:.2f}, {p[t, c]['late']:.2f})" for p in parts)) for t, c in parts[0]]
    if Path("results/timing_causes.json").exists():
        causes = read("timing_causes.json")
        count = Counter((p["model"], p["cause"]) for p in causes["pairs"])
        out += ["", "## Why pairs go wrong", "", f"{len(causes['pairs'])} wrong pairs, 10 from each model, drawn at random with the tables taken in turn, so the counts are not shares of all wrong pairs. In total, {causes['wrong_pairs']['4b']} of {cases['pairs']} pairs are wrong for 4B and {causes['wrong_pairs']['8b']} for 8B. A pair is wrong if any of its flipping columns is not right in both halves. "
                "Claude read the thinking and gave each pair one main cause. This is one reader's judgement. No pair in this sample ignored the prediction moment.", "", row("Main cause", "4B", "8B", "Total"), rule(4)]
        order = Counter(p["cause"] for p in causes["pairs"]).most_common()
        out += [row(c, count["4b", c], count["8b", c], n) for c, n in order]
        out += ["", row("Model", "Pair", "Main cause", "What happened"), rule(4)] + [row(p["model"].upper(), p["pair"].split("-v1-")[1], p["cause"], p["what"]) for p in causes["pairs"]]
    checks = cases["checks"]
    a, b = checks["without the goal, flipping columns"], checks["note style, position and name length"]
    out += ["", "## The cases", "", row("Table", "Pairs", "Different sets of columns and moments", "Columns per case", "Flipping columns", "Times each is shown"), rule(6)]
    for t, r in cases["by_table"].items():
        n = r["flipping_columns"].values()
        out.append(row(t, r["pairs"], r["different_sets"], " to ".join(map(str, r["columns_per_case"])), f"{len(n)} of {r['can_flip']}", str(min(n)) if min(n) == max(n) else f"{min(n)} to {max(n)}"))
    out += ["", f"Shortcut checks, both passed before any model ran: without the goal, AUC {a['auc']:.2f} (limits 0.45 to 0.55), and note style, position and name length, AUC {b['auc']:.2f} (limits 0.40 to 0.60). "
            "The first is 0.50 by construction, because every flipping column appears once as a leak and once as honest.", "",
            "## Limits of this result", "",
            f"- There are {cases['tables']} tables, so the intervals are rough. {sum(len(r['flipping_columns']) == 1 for r in cases['by_table'].values())} of them have a single flipping column, and each table counts the same.",
            "- Small tables repeat the same columns in another order, so their 8 pairs are not 8 independent questions.",
            f"- The answers rest on our own reading of when each column is filled in. The clearest doubt is in Montgomery: we say the inspector fills in the code, condition, item, action and location, and 4B and 8B say the complaint does. Neither gets any of these five right. Without that table, which was looked at only after the results, 8B has {without('8b'):.2f} and 4B {without('4b'):.2f}.",
            "- The tables are public. The models may have read about them during their own training.",
            "- The rivals' settings were chosen with these tables held out in turn, so they saw them a little. That can only favour the rivals.",
            f"- Prompts that left less than 6,480 tokens of room: {sum(models[m]['less_room_than_the_limit'] for m in NAMES)}.",
            f"- Kaggle session hours used: {sum(scores['session_hours']):.2f}. Server problems: {len(scores['problems'])}.", ""]
    Path("results/TIMING.md").write_text("\n".join(out), encoding="utf-8", newline="\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
