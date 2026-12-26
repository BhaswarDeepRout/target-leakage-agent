"""Run the shortcut checks and write results/shortcut_checks.json."""

import json
from pathlib import Path

from run_rivals import load
from leakagent.shortcuts import run

if __name__ == "__main__":
    train_cases, train = load("train", 300, "train-v1")
    dev_cases, dev = load("dev", 60, "dev-v1")
    found = run(train, dev, train_cases, dev_cases)
    Path("results/shortcut_checks.json").write_text(json.dumps(found, indent=1) + "\n", encoding="utf-8", newline="\n")
    for name, r in found.items():
        print(f"{'pass' if r['passed'] else 'FAIL'}  {name}: {r}")
