"""Write DATA.md from the table list, the cards, the labels and the saved checksums."""

import json
from pathlib import Path

SPLITS = {"train": "Train", "dev": "Development", "test_a": "Locked test A", "test_b": "Locked test B (real leaks, nothing planted)"}


def read(path):
    return json.loads(Path(path).read_text("utf-8"))


def cell(text):
    return str(text).replace("|", "/").replace("\n", " ")


info, tables = read("configs/tables.json"), read("results/tables.json")
audit = read("results/label_audit.json")
cards, labels, agreement = read("configs/timeline_cards.json"), read("configs/test_b_labels.json"), read("results/label_agreement.json")
out = ["""# Data and models

Every dataset and model is listed here with its source and licence **before** it is used. If the terms are unclear, it is left out. Tables that identify private people are left out.

Raw data and model weights are not stored or republished in this repository. This file is written by `scripts/write_data_md.py`.

## Privacy

- Names, street addresses, exact coordinates, and officer and contact names are not requested. Where a source only offers whole files, `notebooks/strip_private_columns.py` removes those columns on a private Kaggle machine, and only the reduced table is copied.
- The first copies of two tables still held such details in free text: company street addresses in drug recalls, and a few contact details in school funding comments. Those columns were deleted. `scripts/check_private_text.py` looks for more.
- Race, ethnicity and sex are left out of the police complaints table.

## Checksums

`results/tables.json` holds the SHA-256 of every downloaded file and every reduced table. Several sources are updated daily, so a new download can differ from the saved copy.

## Datasets

"Stage" lists come from the timeline cards in `configs/timeline_cards.json`. Columns whose timing is unclear are kept out of every case.
"""]
for split, title in SPLITS.items():
    names = [n for n, t in info.items() if t["split"] == split]
    out.append(f"\n### {title}: {len(names)} tables\n")
    if split == "test_b":
        out += ["| Table | Licence | Rows | Prediction moment | Outcome | Honest | Leak | Unclear, hidden |", "|---|---|---|---|---|---|---|---|"]
        for n in names:
            found = {k: [c for c, v in labels[n]["columns"].items() if v["label"] == k] for k in ("honest", "leak", "unclear")}
            out.append(f"| [{info[n]['title']}]({info[n]['documentation']}) | {info[n]['licence']} | {tables[n]['rows']:,} | {labels[n]['moment']} | "
                       f"{labels[n]['outcome']} | {len(found['honest'])} | {cell(', '.join(f'`{c}`' for c in found['leak'])) or 'none known'} | {len(found['unclear'])} |")
    else:
        out += ["| Table | Licence | Rows | Outcome | Stages | Columns used | Unclear, left out |", "|---|---|---|---|---|---|---|"]
        for n in names:
            c = cards[n]
            out.append(f"| [{info[n]['title']}]({info[n]['documentation']}) | {info[n]['licence']} | {tables[n]['rows']:,} | {c['outcome']} | "
                       f"{' → '.join(c['stages'])} | {len(c['stage'])} | {len(c['unclear'])} |")
out.append("\nThe sentence behind every test B label is in `configs/test_b_labels.json`.\n")
notes = [f"- **{t['title']}:** {t['note']}" for t in info.values() if t.get("note")]
out.append("### Notes\n\n" + "\n".join(notes) + "\n- **Licences** were checked on 26 December 2026.\n")
a = agreement["all"]
out.append(f"""## How the labels were checked

The first reading and the blind second reading were both done by **AI models, not by people**. The second reader saw the source documentation, the outcome and the prediction moments, but not the first reading, the stages or the data. Before any difference was settled:

| | Columns | Columns fully agreed | Answers agreed | Agreed where both were sure | Kappa |
|---|---|---|---|---|---|""")
for key, label in (("base", "Base tables"), ("test_b", "Test B"), ("all", "All")):
    g = agreement[key]
    out.append(f"| {label} | {g['columns']} | {g['column_agreement']:.1%} | {g['answer_agreement']:.1%} | {g['agreement_where_both_were_sure']:.1%} | {g['kappa']:.2f} |")
out.append("""
An answer is "before", "after" or "unclear" for one column at one prediction moment. Both readings are kept in `results/label_check.json`.

After this check, the project owner found six hotel columns that both readers had wrongly called honest, and one label audit moved more columns to unclear. See [TEST_B_LABELS.md](TEST_B_LABELS.md).

## Models

| Model | Exact revision | Licence | Licence checked on | Use |
|---|---|---|---|---|
| [Qwen3-1.7B, GGUF, Q8_0](https://huggingface.co/Qwen/Qwen3-1.7B-GGUF) | `90862c4b9d2787eaed51d12237eafdfe7c5f6077` | Apache 2.0 | 26 December 2026 | untrained rivals 4 and 5 |
| [Qwen3-4B, GGUF, Q4_K_M](https://huggingface.co/Qwen/Qwen3-4B-GGUF) | `bc640142c66e1fdd12af0bd68f40445458f3869b` | Apache 2.0 | 27 December 2026 | larger untrained model, for reference only, development cases |
| [Qwen3-8B, GGUF, Q4_K_M](https://huggingface.co/Qwen/Qwen3-8B-GGUF) | `7c41481f57cb95916b40956ab2f0b139b296d974` | Apache 2.0 | 27 December 2026 | larger untrained model, for reference only, development cases |
| [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) | `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` | Apache 2.0 | 27 December 2026 | the model that is trained |
| [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` | Apache 2.0 | 27 December 2026 | sentence vectors, a candidate for rival 6 |
| [bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) | `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a` | MIT | 27 December 2026 | sentence vectors, a candidate for rival 6 |

The GGUF versions run on [llama.cpp](https://github.com/ggml-org/llama.cpp) build b13721 (MIT licence). Checksums are in `scripts/run_llm.py`.
""")
Path("DATA.md").write_text("\n".join(out), encoding="utf-8", newline="\n")
print("DATA.md written")

# A readable copy of the test B labels, grouped where columns share a sentence.
page = ["""# Test B labels

Every column of every real test table, with the prediction moment and the source text behind each label. Written by `scripts/write_data_md.py` from `configs/test_b_labels.json`.

- **Leak:** filled in after the prediction moment.
- **Honest:** known at the prediction moment.
- **Unclear:** the source does not settle it. These columns are hidden from the agent and every rival.

Both readings were done by AI models, not by people. No rival or model has been run on these tables.

## What both readers missed

Two AI readers can agree and both be wrong. Both called six hotel columns honest: `adults`, `children`, `meal`, `country`, `assigned_room_type` and `required_car_parking_spaces`. **The project owner, a person, found them** by reading the paper again and checking the data. The paper names the first five in one passage, because guests change such details at check-in. None of the 7,416 bookings with a parking space was cancelled or a no-show. All six are now unclear and hidden.

That led to one label audit over every honest column here and every base-table column that is honest at the first prediction moment. It looks for a value or a blank that almost always goes with one outcome, and rereads the source for each hit. It can only move a column to unclear. """ + f"It checked {audit['columns_checked']} columns, reread {audit['columns_reread']} and moved {audit['columns_moved']}, {sum(1 for t, c in {(h['table'], h['column']) for h in audit['hits'] if h['decision'] == 'moved to unclear'} if t in labels)} of them in test B. The audit was decided by an AI model. Every hit, including those that stay, is in `results/label_audit.json`.\n"]
for n, t in labels.items():
    page += [f"\n## {info[n]['title']}\n", f"- **Source:** {info[n]['documentation']} ({info[n]['licence']})",
             f"- **Predict:** {t['outcome']}", f"- **Moment:** {t['moment']}\n", "| Label | Columns | Source text | Why |", "|---|---|---|---|"]
    groups = {}
    for column, v in t["columns"].items():
        groups.setdefault((v["label"], v["sentence"], v["why"]), []).append(f"`{column}`")
    for (label, sentence, why), columns in sorted(groups.items(), key=lambda g: ["leak", "unclear", "honest"].index(g[0][0])):
        page.append(f"| {label} | {', '.join(columns)} | {cell(sentence)} | {cell(why)} |")
Path("TEST_B_LABELS.md").write_text("\n".join(page) + "\n", encoding="utf-8", newline="\n")
print("TEST_B_LABELS.md written")
