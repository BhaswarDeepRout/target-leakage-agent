"""The full runs of the larger untrained models, in the order fixed in DECISIONS.md.

    python scripts/run_larger.py 1     no thinking: one shot and agent, Qwen3-4B then Qwen3-8B
    python scripts/run_larger.py 2     Qwen3-4B, one shot with thinking
    python scripts/run_larger.py 3     Qwen3-8B, one shot with thinking
    python scripts/run_larger.py 4     both models, one shot with all evidence and thinking (diagnosis only)

Start the same command again after a stop: finished cases are kept. Exit code 3 means it
paused for the battery, 4 means a model reached 0.80 on a slice, so the work stops. Run 4 only
reports such a score.
"""

import json
import subprocess
import sys
from pathlib import Path

STOP_SCORE = 0.80
SETTINGS = {"1": [(m, k, plain, n) for m in ("4b", "8b") for k in ("one-shot", "agent") for plain, n in ((False, 300), (True, 100))],
            "2": [("4b", "one-shot thinking", False, 40), ("4b", "one-shot thinking", True, 100)],
            "3": [("8b", "one-shot thinking", False, 40), ("8b", "one-shot thinking", True, 100)],
            "4": [("4b", "all-evidence thinking", False, 40), ("8b", "all-evidence thinking", False, 40)]}


def saved(model, setting, plain):
    path = Path("results/llm_larger.json")
    data = json.loads(path.read_text("utf-8")) if path.exists() else {}
    return data.get(model, {}).get("plain" if plain else "original", {}).get(setting, {})


def main(number):
    for model, setting, plain, count in SETTINGS[number]:
        kind, *thinking = setting.split()
        command = [sys.executable, "-W", "ignore", "scripts/run_llm.py", kind, "--model", model, "--cases", str(count), *(["--thinking"] if thinking else []), *(["--plain"] if plain else [])]
        for _ in range(3):  # cases that were lost with a crashed server are run again
            if saved(model, setting, plain).get("cases") == count:
                break
            print("###", model, setting, "plain" if plain else "original", flush=True)
            code = subprocess.run(command).returncode
            if code:
                sys.exit(code)
        r = saved(model, setting, plain)
        if r.get("cases") != count:
            sys.exit(f"only {r.get('cases', 0)} of {count} cases finished")
        if r["score"] >= STOP_SCORE:
            print(f"{model} {setting} scores {r['score']:.3f}, which is {STOP_SCORE} or more")
            if number != "4":
                sys.exit(4)
    print("finished")


if __name__ == "__main__":
    main(sys.argv[1])
