"""Rivals 1 to 3 and the scripted expert on the development cases.

Settings are chosen on train tables only. Writes results/rivals_dev.json.
"""

import json
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from leakagent.cases import DATA, make_cases, tables  # noqa: E402
from leakagent.expert import investigate  # noqa: E402
from leakagent.plain import CAP, make_plain  # noqa: E402
from leakagent.rivals import Boosted, Rules, Scan, answers_from, frame_of  # noqa: E402
from leakagent.score import evaluate, interval  # noqa: E402

CACHE = DATA.parent / "cases"


def build(job):
    """Seeds that start with "plain" give plain cases. The cap holds for training sets only."""
    name, count, seed = job
    cases = make_plain(name, count, seed, CAP if "train" in seed else None) if seed.startswith("plain") else make_cases(name, count, seed)
    return cases, frame_of(cases)


def load(split, count, seed):
    import pandas as pd

    path = CACHE / f"{split}-{count}-{seed}.pkl"
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        with ProcessPoolExecutor(6) as pool:
            parts = list(pool.map(build, [(n, count, seed) for n in tables(split)]))
        path.write_bytes(pickle.dumps(([c for p in parts for c in p[0]], pd.concat([p[1] for p in parts], ignore_index=True))))
    return pickle.loads(path.read_bytes())


def summary(cases, answers):
    r = evaluate(cases, answers)
    r["interval"] = interval(r["by_table"])
    r["flip_interval"] = interval(r["flip_by_table"])
    return r


if __name__ == "__main__":
    train_cases, train = load("train", 300, "train-v1")
    dev_cases, dev = load("dev", 60, "dev-v1")
    out = {}
    expert = {}
    for c in dev_cases:
        i = investigate(c)
        expert[c.id] = (i.submitted, i.questions)
    out["scripted expert"] = summary(dev_cases, expert)
    for name, rival in (("1 scan", Scan()), ("2 rules", Rules()), ("3 LightGBM", Boosted())):
        rival.fit(train)
        out[name] = summary(dev_cases, answers_from(dev, rival.flag(dev)))
        out[name]["train_score"] = summary(train_cases, answers_from(train, rival.flag(train)))["score"]
        out[name]["settings"] = getattr(rival, "settings", {"limit": getattr(rival, "limit", None)})
    out["flag nothing"] = summary(dev_cases, answers_from(dev, dev["strength"] > 2))
    out["flag everything"] = summary(dev_cases, answers_from(dev, dev["strength"] > 0))
    Path("results/rivals_dev.json").write_text(json.dumps(out, indent=1, default=float) + "\n", encoding="utf-8", newline="\n")
    for name, r in out.items():
        print(f"{name:16} {r['score']:.3f} [{r['interval'][0]:.3f}, {r['interval'][1]:.3f}] leak {r['score_when_there_is_a_leak']:.2f} none {r['score_when_there_is_none']:.2f} "
              f"found {r['leaks_found']:.2f} accused {r['honest_accused']:.2f} flip {r['flip']['score']:.2f} planted {r['flip_planted']['score']:.2f} original {r['flip_original']['score']:.2f}", r.get("settings", ""))
