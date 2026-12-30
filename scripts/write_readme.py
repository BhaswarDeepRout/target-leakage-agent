"""Write the results part of README.md, between the two marker lines, from the saved results.

    python scripts/write_readme.py

The header picture and everything after the second marker are written by hand and not touched.
"""

import json
from pathlib import Path

from leakagent.score import gap

read = lambda path: json.loads(Path(path).read_text("utf-8"))
NAMES = {"8b": "Qwen3-8B (4-bit)", "4b": "Qwen3-4B (4-bit)", "1.7b": "Qwen3-1.7B (8-bit)"}
RIVALS = {"3 LightGBM": "LightGBM", "6 meaning matcher": "meaning matcher", "2 rules": "simple rules", "1 scan": "single-column scan"}
START, END = "<!-- results: written by scripts/write_readme.py -->", "<!-- end of results -->"
row = lambda *cells: "| " + " | ".join(map(str, cells)) + " |"
rule = lambda n: "|" + "---|" * n
span = lambda i: f"{i[0]:.2f} to {i[1]:.2f}"
signed = lambda d, i: f"{d:+.2f} ({i[0]:+.2f} to {i[1]:+.2f})"
TABLE, COLUMN = "sf_permits", "approved_date"  # the example


def timing():
    cases, scores, rivals = read("results/timing_cases.json"), read("results/timing_scores.json"), read("results/timing_rivals.json")["rivals"]
    models = {m: scores["models"][m]["6480"] for m in NAMES}
    card, note = read("configs/timeline_cards.json")[TABLE], read("configs/column_notes.json")[TABLE]["columns"][COLUMN]
    when = {m["last_stage"]: m["text"] for m in card["moments"]}
    stage = card["stage"][COLUMN]
    right = {m: next(c for c in models[m]["by_column"] if (c["table"], c["column"]) == (TABLE, COLUMN)) for m in ("8b", "4b")}
    pairs = right["8b"]["pairs"]
    best = max(rivals[k]["both_halves"] for k in RIVALS)
    gap_ = scores["4B minus 8B"]["6480"]
    out = [f"**Example from the timing set.** In San Francisco's building permits, the column `{COLUMN}` has the note \"{note}\". The goal is to predict whether {card['outcome']}.", "",
           row("Time of prediction", f"`{COLUMN}` is"), rule(2),
           row(when[stage - 1], "**a leak**: nobody knows it yet"), row(when[stage], "**honest**: it is already filled in"), "",
           f"The name and note are the same both times. Only the moment changes. This is one of the easier columns: Qwen3-8B got both halves right in {round(right['8b']['both'] * pairs)} of {pairs} pairs and Qwen3-4B in {round(right['4b']['both'] * pairs)} of {pairs}.", "",
           "## Interim result: the timing set", "",
           f"**Often, but not reliably.** The timing set has {cases['pairs']} pairs of cases from {cases['tables']} public tables, with {cases['different_flipping_columns']} real columns that flip like the one above. A column counts only if the answer is right at **both** moments. Guessing at random scores at most 25%.", "",
           row("Who", "Right at both moments", "95% interval"), rule(3)]
    out += [row(f"{NAMES[m]}, untrained", f"**{r['both_halves']:.0%}**", f"{r['interval'][0]:.0%} to {r['interval'][1]:.0%}") for m, r in models.items()]
    out += [row(label, f"{rivals[k]['both_halves']:.0%}", f"{rivals[k]['interval'][0]:.0%} to {rivals[k]['interval'][1]:.0%}") for k, label in RIVALS.items()]
    miss = models["8b"]
    singles = sum(len(t["flipping_columns"]) == 1 for t in cases["by_table"].values())
    out += ["", f"There is no clear winner between the two larger models: 4B minus 8B is {100 * gap_['difference']:+.0f} points ({100 * gap_['interval'][0]:+.0f} to {100 * gap_['interval'][1]:+.0f}). "
            f"The usual mistake is a missed leak. Qwen3-8B missed {1 - miss['early_half']:.0%} of the flipping columns when they were leaks and accused {1 - miss['late_half']:.0%} of them when they were honest.", "",
            "**What this does not show:**", "",
            "- **The models are untrained.** They are the Qwen3 files as published, and nothing was trained for this result.",
            f"- **There are only {cases['tables']} tables**, so the intervals are rough, and {singles} of the tables have a single flipping column.",
            "- **The answer key is our own reading** of when each column is filled in. For Montgomery's housing table the labels are debatable: we say the inspector fills in five of its columns, and the two larger models treat them as part of the complaint. We keep our labels.",
            "- **The tables are public**, so the models may have read about them before.", "",
            "All tables, columns and mistakes: [results/TIMING.md](results/TIMING.md).", ""]
    assert best < models["1.7b"]["both_halves"], "the text above assumes that every model beats every rival"
    return out


def development():
    models = read("results/llm_kaggle.json")["models"]
    out = ["## Development scores", "",
           "Development cases were used while building the project. A case scores 1 when the named columns are exactly right and 0 when none of the leaks is found, with part of a point in between. In a case without a leak, any accused column gives 0. The same untrained models answer from names and notes, and are compared with the best of the simpler systems on the same cases.", "",
           row("Cases", "Who", "Score", "95% interval", "Difference from the best rival"), rule(5)]
    lost = {}
    for slice_, label, file in (("original", "with planted leaks", "rivals_dev.json"), ("plain", "real columns only", "rivals_plain.json")):
        rivals = read(f"results/{file}")
        key = max((k for k in rivals if k[0] in "1236"), key=lambda k: rivals[k]["score"])
        first = models["8b"][slice_]["one-shot thinking"]["6480"]
        same = list(first["case_scores"])
        score = sum(rivals[key]["case_scores"][k] for k in same) / len(same)
        for m in NAMES:
            r = models[m][slice_]["one-shot thinking"]["6480"]
            d, i = gap(r, rivals[key])
            lost[slice_, m] = d < 0, i[1] < 0
            out.append(row(f"{len(same)} {label}", NAMES[m], f"{r['score']:.2f}", span(r["interval"]), ("**loses:** " if d < 0 else "") + signed(d, i)))
        out.append(row(f"{len(same)} {label}", f"best rival: {key[2:]}", f"{score:.2f}", "", ""))
    assert all(lost["original", m] == (True, True) for m in NAMES) and lost["plain", "1.7b"] == (True, False) and not lost["plain", "4b"][0] and not lost["plain", "8b"][0], "the text below no longer fits"
    return out + ["", "**With planted leaks, every model loses clearly to the best rival.** That rival also reads logs and value patterns, which the models did not see here. The larger models still lost when they were given the same evidence. "
                  "On real columns, Qwen3-1.7B is slightly behind the best rival, with an interval that includes 0, and the two larger models are ahead. There are only 5 development tables. Details: [results/KAGGLE.md](results/KAGGLE.md) and [results/RIVALS.md](results/RIVALS.md).", ""]


def main():
    path = Path("README.md")
    text = path.read_text("utf-8")
    before, rest = text.split(START)
    after = rest.split(END)[1]
    path.write_text(before + START + "\n\n" + "\n".join(timing() + development()) + "\n" + END + after, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
