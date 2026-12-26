"""Pack cases as text answers for the Kaggle training test. No table row is included.

    python scripts/make_training_bundle.py FOLDER

Writes worked examples, cases for reinforcement learning and 20 development cases, each
with both kinds of case. The folder is meant for a private Kaggle dataset.
"""

import json
import random
import shutil
import sys
from pathlib import Path

from run_rivals import load
from leakagent.packed import pack
from leakagent.worked import example

WORKED, PLAY, PLAIN = 400, 100, 0.4


def mix(original, plain, count, rng):
    k = round(count * PLAIN)
    chosen = rng.sample(original, count - k) + rng.sample(plain, k)
    rng.shuffle(chosen)
    return chosen


if __name__ == "__main__":
    folder, rng = Path(sys.argv[1]), random.Random("milestone-3")
    folder.mkdir(parents=True, exist_ok=True)
    original, plain = load("train", 300, "train-v1")[0], load("train", 200, "plain-train-v1")[0]
    worked, play = mix(original, plain, WORKED, rng), mix(original, plain, PLAY, rng)
    dev = rng.sample(load("dev", 60, "dev-v1")[0], 10) + rng.sample(load("dev", 20, "plain-dev-v1")[0], 10)
    write = lambda name, rows: (folder / name).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8", newline="\n")
    packed = [(c, pack(c)) for c in worked]
    write("worked.jsonl", [{"id": p["id"], "kind": p["kind"], "messages": example(c, p)} for c, p in packed])
    write("play.jsonl", [pack(c) for c in play])
    write("dev.jsonl", [pack(c) for c in dev])
    shutil.copy("src/leakagent/packed.py", folder / "packed.py")
    print({f.name: f.stat().st_size for f in folder.iterdir()})
