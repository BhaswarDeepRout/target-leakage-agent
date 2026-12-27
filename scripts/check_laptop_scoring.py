"""Milestone 4, Step 3: does the laptop give the same answers as Kaggle?

    python scripts/check_laptop_scoring.py run       score 40 development cases on the laptop
    python scripts/check_laptop_scoring.py compare   compare with the Kaggle answers that exist

The 40 cases are the 20 that Kaggle scored in Milestone 3 and 20 more, half of each kind.
"""

import hashlib
import json
import random
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HOME = Path.home() / "leakdata"
KAGGLE, FOLDER, MODEL = HOME / "kaggle", HOME / "kaggle" / "laptop-check", HOME / "kaggle" / "out-convert"
PORT, SLOTS, CONTEXT = 8092, 4, 6144
rows = lambda path: [json.loads(line) for line in path.read_text("utf-8").splitlines()]


def cases():
    path = FOLDER / "dev40.jsonl"
    if not path.exists():
        from run_rivals import load
        from leakagent.packed import pack

        FOLDER.mkdir(parents=True, exist_ok=True)
        first = rows(KAGGLE / "tla-training-test" / "dev.jsonl")
        rng, seen = random.Random("laptop-check"), {c["id"] for c in first}
        more = [c for split, seed in ((60, "dev-v1"), (20, "plain-dev-v1")) for c in rng.sample([c for c in load("dev", split, seed)[0] if c.id not in seen], 10)]
        path.write_text("\n".join(json.dumps(c, ensure_ascii=False) for c in first + [pack(c) for c in more]) + "\n", encoding="utf-8", newline="\n")
    return rows(path)


def run():
    from leakagent.play import Writer, play

    made = json.loads((MODEL / "report_convert.json").read_text("utf-8"))
    template = (MODEL / "chat_template.jinja").read_bytes().decode("utf-8")
    assert hashlib.sha256(template.encode()).hexdigest() == made["template_sha256"]
    chosen, write = cases(), Writer(HOME / "llm" / "tokenizer", template, f"http://127.0.0.1:{PORT}")
    from leakagent.packed import prompt_of
    for case in chosen:  # the laptop must build exactly the text that Kaggle builds
        if case["id"] in made["first_prompts"]:
            assert hashlib.sha256(write.text(prompt_of(case)).encode()).hexdigest() == made["first_prompts"][case["id"]]["sha256"], case["id"]
    log = open(FOLDER / "server.log", "w")
    server = subprocess.Popen([str(HOME / "llm" / "vulkan" / "llama-server.exe"), "-m", str(MODEL / made["file"]), "-ngl", "99", "--port", str(PORT), "--host", "127.0.0.1", "-c", str(CONTEXT * SLOTS), "-np", str(SLOTS)], stdout=log, stderr=log)
    try:
        for _ in range(120):
            try:
                if json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2)).get("status") == "ok":
                    break
            except OSError:
                time.sleep(1)
        start = time.time()
        with ThreadPoolExecutor(SLOTS) as pool:
            done = list(pool.map(lambda c: play(c, write), chosen))
        took = time.time() - start
    finally:
        server.terminate()
    (FOLDER / "answers_laptop.json").write_text(json.dumps({"seconds": round(took, 1), "model_sha256": made["sha256"], "answers": done}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(done)} cases in {took:.0f} s, {took / len(done):.1f} s each")


def compare():
    laptop = json.loads((FOLDER / "answers_laptop.json").read_text("utf-8"))
    here = {a["id"]: a for a in laptop["answers"]}
    there = {a["id"]: a for path in (KAGGLE / "out-train" / "answers_grpo_train.json", FOLDER / "answers_kaggle_more.json") if path.exists() for a in json.loads(path.read_text("utf-8"))}
    both = [i for i in here if i in there]
    same = lambda i: None not in (here[i]["submitted"], there[i]["submitted"]) and set(here[i]["submitted"]) == set(there[i]["submitted"]) or here[i]["submitted"] is there[i]["submitted"] is None
    mean = lambda side, ids: round(sum(side[i]["score"] for i in ids) / len(ids), 4)
    out = {"cases_needed": 40, "cases_scored_both_ways": len(both), "average_kaggle": mean(there, both), "average_laptop": mean(here, both), "difference": round(mean(here, both) - mean(there, both), 4),
           "same_submitted_answer": sum(map(same, both)), "cases_where_kaggle_named_a_column": sum(bool(there[i]["submitted"]) for i in both), "same_words_throughout": sum(here[i]["said"] == there[i]["said"] for i in both), "laptop_average_on_all_40": mean(here, list(here)),
           "seconds_per_case_laptop": round(laptop["seconds"] / len(here), 1), "laptop_runs_at_once": SLOTS, "model_sha256": laptop["model_sha256"],
           "different": [{"id": i, "kaggle": there[i]["submitted"], "laptop": here[i]["submitted"], "score_kaggle": round(there[i]["score"], 3), "score_laptop": round(here[i]["score"], 3)} for i in both if not same(i)]}
    out["passed"] = abs(out["difference"]) <= 0.03 and out["same_submitted_answer"] >= 36 if len(both) == 40 else None  # None: not decided yet
    Path("results/laptop_check.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    {"run": run, "compare": compare}[sys.argv[1]]()
