"""Write results/KAGGLE.md: the untrained models with thinking, scored on Kaggle.

Every number is read from saved results. The laptop scores are shown beside the Kaggle
scores and never mixed with them. The two kinds of case are never averaged.
"""

import json
from pathlib import Path

from leakagent.score import gap

NAMES = {"1.7b": "Qwen3-1.7B (8-bit)", "4b": "Qwen3-4B (4-bit)", "8b": "Qwen3-8B (4-bit)"}
EVIDENCE = {"one-shot thinking": "names and notes", "all-evidence thinking": "all evidence"}
LIMITS = {"6480": "6,480", "2500": "2,500"}
read = lambda name: json.loads(Path("results", name).read_text("utf-8"))
signed = lambda d: f"{d[0]:+.3f} ({d[1][0]:+.2f} to {d[1][1]:+.2f})"
percent = lambda x: "-" if x is None else f"{x:.0%}"
row = lambda *cells: "| " + " | ".join(map(str, cells)) + " |"
rule = lambda n: "|" + "---|" * n


def laptop(model, slice_, setting):
    if model == "1.7b":
        return read({"original": "llm_dev.json", "plain": "llm_plain.json"}[slice_])[setting]
    return read("llm_larger.json")[model][slice_][setting]


def part(title, slice_, rivals, models):
    best = max((k for k in rivals if k[0] in "1236"), key=lambda k: rivals[k]["score"])
    rows = [(m, s, limits, laptop(m, slice_, s)) for s in EVIDENCE for m in NAMES if (limits := models[m][slice_].get(s))]
    same = list(rows[0][2]["6480"]["case_scores"])
    assert all(set(r["case_scores"]) == set(same) for _, _, limits, old in rows for r in (*limits.values(), old)), "the cases differ"
    mean = lambda r: sum(r["case_scores"][k] for k in same) / len(same)
    out = [f"## {title}", "", f"{len(same)} cases. On these cases the best rival, **{best[2:]}**, scores {mean(rivals[best]):.3f} and flagging nothing scores {mean(rivals['flag nothing']):.3f}.", "",
           row("Model", "Evidence", "Limit", "Score", "95% interval", "Cut off", "Difference from the best rival", "Old score: 4 at once, laptop, 2,500", "Old cut off"), rule(9)]
    for m, s, limits, old in rows:
        for k, label in LIMITS.items():
            r = limits[k]
            out.append(row(NAMES[m], EVIDENCE[s], label, f"**{r['score']:.3f}**" if k == "6480" else f"{r['score']:.3f}", f"{r['interval'][0]:.2f} to {r['interval'][1]:.2f}", f"{r['cut_off']} ({r['cut_off'] / r['cases']:.0%})", signed(gap(r, rivals[best])),
                           f"{old['score']:.3f}" if k == "2500" else "", old["no_answer"] if k == "2500" else ""))
    out += ["", "### What the limit alone changes", "", "The same runs, scored at both limits. Only answers longer than 2,500 tokens differ.", "", row("Model", "Evidence", "Longer than 2,500", "Of these, finished by 6,480", "Average score of all the longer answers", "Change in score"), rule(6)]
    for m, s, limits, _ in rows:
        a, b = limits["6480"], limits["2500"]
        out.append(row(NAMES[m], EVIDENCE[s], b["cut_off"], b["cut_off"] - a["cut_off"], "-" if a["long_score"] is None else f"{a['long_score']:.3f}", signed(gap(a, b))))
    out += ["", "### What is behind the scores", "", row("Model", "Evidence", "Limit", "Leaks found", "Honest accused", "Score, leak present", "Score, no leak", "Flipping columns right in both halves", "Unreadable answers"), rule(9)]
    for m, s, limits, _ in rows:
        for k, label in LIMITS.items():
            r = limits[k]
            out.append(row(NAMES[m], EVIDENCE[s], label, percent(r["leaks_found"]), percent(r["honest_accused"]), f"{r['score_when_there_is_a_leak']:.2f}", f"{r['score_when_there_is_none']:.2f}",
                           "no complete pair" if not r["flip"]["columns"] else f"{round(r['flip']['score'] * r['flip']['columns'])} of {r['flip']['columns']}", r["unreadable"]))
    kinds = rows[0][2]["6480"]["leaks_found_by_kind"]
    out += ["", "### Leaks found by kind, 6,480 tokens", "", row("Kind", "Columns", *(f"{NAMES[m].split(' ')[0]}, {EVIDENCE[s]}" for m, s, _, _ in rows)), rule(2 + len(rows))]
    out += [row(k, v["columns"], *(percent(limits["6480"]["leaks_found_by_kind"][k]["found"]) for _, _, limits, _ in rows)) for k, v in kinds.items()]
    tables = sorted(rivals[best]["by_table"])
    out += ["", "### Score by table, 6,480 tokens", "", row("Model", "Evidence", *tables), rule(2 + len(tables))]
    out += [row(NAMES[m], EVIDENCE[s], *(f"{limits['6480']['by_table'][t]:.2f}" for t in tables)) for m, s, limits, _ in rows]
    return out + [""]


if __name__ == "__main__":
    saved = read("llm_kaggle.json")
    text = ["# Untrained models with thinking, scored on Kaggle", "",
            "Written by `scripts/write_kaggle_table.py`. Development cases only. Two T4 cards, one case at a time on each, llama.cpp b13721 built for CUDA, temperature 0. "
            f"The {saved['pilot_cases_repeated_word_for_word']} of 9 pilot cases that ran again in the full run gave the same words. Intervals are 95% and resample whole tables, so with 5 tables they are rough.", "",
            "The two limits come from the same runs: at 2,500 tokens, a longer answer counts as no answer. A case with no answer scores 0. "
            "**The old laptop scores ran 4 at once, which does not give the same answers twice. They are shown for reference and are never mixed with these.**", ""]
    text += part("Original cases", "original", read("rivals_dev.json"), saved["models"]) + part("Plain cases", "plain", read("rivals_plain.json"), saved["models"])
    Path("results/KAGGLE.md").write_text("\n".join(text), encoding="utf-8", newline="\n")
    print("\n".join(text))
