"""Write results/LARGER.md: the larger untrained models on the development cases.

Every number is read from saved results. The two kinds of case are never averaged.
"""

import json
from pathlib import Path

from leakagent.score import gap, interval, table_of

NAMES = {"1.7b": "Qwen3-1.7B (8-bit)", "4b": "Qwen3-4B (4-bit)", "8b": "Qwen3-8B (4-bit)"}
SETTINGS = ("one-shot", "agent", "one-shot thinking")
LEFT_OUT = ("animal_shelter", "garment_teams")
read = lambda name: json.loads(Path("results", name).read_text("utf-8"))
signed = lambda d: f"{d[0]:+.3f} ({d[1][0]:+.2f} to {d[1][1]:+.2f})"
percent = lambda x: "-" if x is None else f"{x:.0%}"


def part(title, slice_, rivals, small, larger):
    best = max((k for k in rivals if k[0] in "1236"), key=lambda k: rivals[k]["score"])
    rows = [(m, s, r) for s in SETTINGS for m, r in [("1.7b", small[s]), *((m, larger.get(m, {}).get(slice_, {}).get(s)) for m in ("4b", "8b"))] if r]
    out = [f"## {title}", "", f"Best rival: **{best[2:]}**, {rivals[best]['score']:.3f} ({rivals[best]['interval'][0]:.2f} to {rivals[best]['interval'][1]:.2f}). Flagging nothing scores {rivals['flag nothing']['score']:.3f}.", "",
           "| Setting | Model | Cases | Score | 95% interval | No answer | Difference from the best rival | Difference from Qwen3-1.7B |", "|---|---|---|---|---|---|---|---|"]
    for m, s, r in rows:
        out.append(f"| {s} | {NAMES[m]} | {r['cases']} | {r['score']:.3f} | {r['interval'][0]:.2f} to {r['interval'][1]:.2f} | {r['no_answer'] / r['cases']:.1%} ({r['no_answer']}) | {signed(gap(r, rivals[best]))} | {'-' if m == '1.7b' else signed(gap(r, small[s]))} |")
    names = sorted(rivals[best]["by_table"])
    out += ["", "### Score by table", "", "| Setting | Model | " + " | ".join(names) + " |", "|---|---|" + "---|" * len(names)]
    out += [f"| {s} | {NAMES[m]} | " + " | ".join(f"{r['by_table'][t]:.2f}" for t in names) + " |" for m, s, r in rows]
    out += [f"| rival | {k[2:] if k[0].isdigit() else k} | " + " | ".join(f"{rivals[k]['by_table'][t]:.2f}" for t in names) + " |" for k in (best, "flag nothing")]
    out += ["", "### What is behind the scores", "", "| Setting | Model | Score, leak present | Score, no leak | Leaks found | Honest accused | Flip score | Questions | Server errors |", "|---|---|---|---|---|---|---|---|---|"]
    out += [f"| {s} | {NAMES[m]} | {r['score_when_there_is_a_leak']:.2f} | {r['score_when_there_is_none']:.2f} | {percent(r['leaks_found'])} | {percent(r['honest_accused'])} | {'-' if r['sample'] else percent(r['flip']['score'])} | {r['questions']:.1f} | {r['server_errors']} |" for m, s, r in rows]
    return out + [""]


def limits(goals):
    single = [t.replace("_", " ") for t, n in goals.items() if n == 1]
    return ["## Limits", "", f"- **Few different questions on the plain slice.** Its {sum(goals.values())} different goals are spread over {len(goals)} tables. {', '.join(single[:-1]).capitalize()} and {single[-1]} have one goal each, so their cases are close to the same question asked many times.",
            "- **One shot sees less than the best rivals.** The model sees only the goal, names and notes, never logs or value patterns. Rivals 1, 2, 3 and 6 can use the answers of `list_columns`, `column_note`, `filled_when`, `profile` and `strength` for every column. So one shot against a rival compares both the method and the evidence.", ""]


def without(rivals, small, larger):
    """The plain slice again, without two tables that ask one question each."""
    keep = lambda r: {**r, "by_table": {t: v for t, v in r["by_table"].items() if t not in LEFT_OUT}, "case_scores": {k: v for k, v in r["case_scores"].items() if table_of(k) not in LEFT_OUT}}
    mean = lambda r: sum(r["case_scores"].values()) / len(r["case_scores"])
    rivals = {k: keep(r) for k, r in rivals.items()}
    first, best = (max((k for k in rivals if k[0] in "1236"), key=key) for key in (lambda k: rivals[k]["score"], lambda k: mean(rivals[k])))
    count = len(rivals[best]["case_scores"])
    out = [f"### Without {' and '.join(t.replace('_', ' ') for t in LEFT_OUT)}", "", f"The other {count} plain cases, on {len(rivals[best]['by_table'])} tables. With so few tables the intervals say little.", "",
           f"| Setting | Model | Score | 95% interval | Difference from {first[2:]} (best on all plain cases) | Difference from {best[2:]} (best on these) |", "|---|---|---|---|---|---|"]
    for s in SETTINGS:
        for m, r in (("1.7b", small[s]), *((m, larger[m]["plain"][s]) for m in ("4b", "8b"))):
            r = keep(r)
            low, high = interval(r["by_table"])
            out.append(f"| {s} | {NAMES[m]} | {mean(r):.3f} | {low:.2f} to {high:.2f} | {signed(gap(r, rivals[first]))} | {signed(gap(r, rivals[best]))} |")
    for k in dict.fromkeys((first, best, "flag nothing")):
        low, high = interval(rivals[k]["by_table"])
        out.append(f"| rival | {k[2:] if k[0].isdigit() else k} | {mean(rivals[k]):.3f} | {low:.2f} to {high:.2f} | {'-' if k == first else signed(gap(rivals[k], rivals[first]))} | {'-' if k == best else signed(gap(rivals[k], rivals[best]))} |")
    return out + [""]


def evidence(rivals, small, larger):
    """One shot with all evidence, for diagnosis, on the 40 original cases."""
    name, best = "all-evidence thinking", max((k for k in rivals if k[0] in "1236"), key=lambda k: rivals[k]["score"])
    rows = [(m, larger[m]["original"][name]) for m in ("4b", "8b") if name in larger[m]["original"]]
    if not rows:
        return []
    same = list(rows[0][1]["case_scores"])
    mean = lambda r: sum(r["case_scores"][k] for k in same) / len(same)
    out = ["## Diagnosis: one shot with all evidence", "", f"The model gets the goal and what five tools answer for every column, with thinking on, on {len(same)} original cases. This setting was added after the results above were seen. "
           f"It is for diagnosis only. On these cases {best[2:]} scores {mean(rivals[best]):.3f} and flagging nothing scores {mean(rivals['flag nothing']):.3f}.", "",
           "| Model | Evidence | Score | 95% interval | No answer | Honest accused | Difference from the best rival | Difference from names and notes only |", "|---|---|---|---|---|---|---|---|"]
    for m, r in rows:
        for label, x in (("names and notes", larger[m]["original"]["one-shot thinking"]), ("all evidence", r)):
            out.append(f"| {NAMES[m]} | {label} | {x['score']:.3f} | {x['interval'][0]:.2f} to {x['interval'][1]:.2f} | {x['no_answer'] / x['cases']:.1%} ({x['no_answer']}) | {percent(x['honest_accused'])} | {signed(gap(x, rivals[best]))} | {signed(gap(r, larger[m]['original']['one-shot thinking'])) if x is r else '-'} |")
    kinds = rows[0][1]["leaks_found_by_kind"]
    pairs = [(m, label, x["leaks_found_by_kind"]) for m, r in rows for label, x in (("names and notes", larger[m]["original"]["one-shot thinking"]), ("all evidence", r))]
    out += ["", "### Leaks found by kind", "", "| Kind | Columns | " + " | ".join(f"{NAMES[m].split(' ')[0]}, {label}" for m, label, _ in pairs) + " |", "|---|---|" + "---|" * len(pairs)]
    out += [f"| {k} | {kinds[k]['columns']} | " + " | ".join(percent(x[k]["found"]) for _, _, x in pairs) + " |" for k in sorted(kinds)]
    out += ["| **all** | " + str(sum(v["columns"] for v in kinds.values())) + " | " + " | ".join(percent(x["leaks_found"]) for m, r in rows for x in (larger[m]["original"]["one-shot thinking"], r)) + " |"]
    names = sorted(rows[0][1]["by_table"])
    out += ["", "### Score by table", "", "| Model | Evidence | " + " | ".join(names) + " |", "|---|---|" + "---|" * len(names)]
    out += [f"| {NAMES[m]} | {label} | " + " | ".join(f"{x['by_table'][t]:.2f}" for t in names) + " |" for m, r in rows for label, x in (("names and notes", larger[m]["original"]["one-shot thinking"]), ("all evidence", r))]
    return out + [""]


def main():
    larger = read("llm_larger.json")
    out = ["# Larger untrained models on the development cases", "",
           "Written by `scripts/write_larger_table.py`. For reference only: these models do not have to be beaten. Differences are on the same cases. Intervals are 95% and resample whole tables, so with 5 tables they are rough. "
           "A case with no answer scores 0. That happens when the answer limit cuts it off (300 tokens, 2,500 with thinking), when it cannot be read, when an agent breaks the tool format three times, or when the server returns an error. "
           "Qwen3-1.7B ran in 8-bit and the larger models in 4-bit, so a gap between models mixes size and number format. The agent with thinking was not run for the larger models.", "",
           "**All model scores here: 4 at once, laptop.** Run that way, the same case does not always get the same answer, and the intervals do not show it. Final model scores come only from Kaggle: see [KAGGLE.md](KAGGLE.md). The two are never mixed.", ""]
    out += limits(read("plain_cases.json")["development"]["different_goals_by_table"])
    out += part("Original cases", "original", read("rivals_dev.json"), read("llm_dev.json"), larger)
    out += part("Plain cases", "plain", read("rivals_plain.json"), read("llm_plain.json"), larger)
    out += without(read("rivals_plain.json"), read("llm_plain.json"), larger)
    out += evidence(read("rivals_dev.json"), read("llm_dev.json"), larger)
    Path("results/LARGER.md").write_text("\n".join(out), encoding="utf-8", newline="\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
