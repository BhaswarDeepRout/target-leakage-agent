"""Write the prompts of the 500 thinking cases for a private Kaggle dataset.

    python scripts/make_scoring_bundle.py FOLDER

One line per case and model: the messages the model gets. No answer key, no table row, no
code of this project. Only development tables are used.
"""

import json
import sys
from pathlib import Path

from repeat_check import chosen
from rerun_cutoffs import jobs
from run_llm import MODELS
from leakagent.cases import tables
from leakagent.llm import all_evidence_prompt, one_shot_prompt

if __name__ == "__main__":
    folder, dev, rows = Path(sys.argv[1]), set(tables("dev")), []
    folder.mkdir(parents=True, exist_ok=True)
    for model in MODELS:
        pilot = {j.id for j in chosen(model)}
        for cut, finished in jobs(model):
            for j in cut + finished:
                assert j.case.table in dev, j.case.table
                messages = (all_evidence_prompt if j.setting.startswith("all") else one_shot_prompt)(j.case)
                rows.append({"model": model, "id": j.id, "pilot": j.id in pilot, "messages": messages})
    assert len(rows) == len({(r["model"], r["id"]) for r in rows}) == 500 and sum(r["pilot"] for r in rows) == 9
    (folder / "cases.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8", newline="\n")
    print({f.name: f.stat().st_size for f in folder.iterdir()}, sorted({r["id"].split("-v1-")[1].split("-")[0] for r in rows}))
