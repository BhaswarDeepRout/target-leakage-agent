"""How long would full runs of the larger untrained models take on this laptop?

    python scripts/estimate_llm_time.py

Reads the 5-case timing runs and writes results/larger_model_timing.json. No score is read.
Runs that were interrupted by the battery or by hibernation are not used.

Five cases with four at once end with one case running alone, so the clock time per case is
too high for a long run, and the time inside each case divided by four is too low. Both are
used, each with and without a correction for whether these 5 cases are typical. The
correction comes from Qwen3-1.7B, which ran the same 5 cases and many more. The lowest and
highest of the four numbers are the range.
"""

import json
from pathlib import Path

RUNS = Path.home() / "leakdata" / "llm" / "runs"
SETTINGS = ("one-shot", "one-shot thinking", "agent", "agent thinking")


def rows(path):
    return [json.loads(line) for line in path.read_text("utf-8").splitlines()]


def mean(values):
    values = list(values)
    return sum(values) / len(values)


def main():
    out = {"cases_timed_per_setting": 5, "unit": "hours", "models": {}}
    timing = rows(RUNS / "timing.jsonl")
    for model in ("4b", "8b"):
        for setting in SETTINGS:
            clock = [t for t in timing if t["model"] == model and t["setting"] == setting and not t["plain"] and t["cases"] == 5 and not t["slept"] and not t["paused"]]
            if not clock:
                continue
            clock, file = clock[0], setting.replace(" ", "-") + ".jsonl"
            timed = rows(RUNS / model / file)[: clock["cases"]]
            small, small_plain = {r["id"]: r["seconds"] for r in rows(RUNS / file)}, [r["seconds"] for r in rows(RUNS / ("plain-" + file))]
            typical = mean(small.values()) / mean(small[r["id"]] for r in timed)
            plain = mean(small_plain) / mean(small.values())
            per_case = [clock["seconds"] / clock["cases"], sum(r["seconds"] for r in timed) / clock["at_once"] / clock["cases"]]
            per_case = [p * c for p in per_case for c in (1, typical)]
            hours = lambda n, factor=1.0: [round(n * factor * f(per_case) / 3600, 2) for f in (min, max)]
            out["models"].setdefault(model, {})[setting] = {
                "cases": clock["cases"], "clock_seconds": clock["seconds"], "at_once": clock["at_once"], "power": clock["power"], "disk_free_gb": clock["disk_free_gb"],
                "seconds_inside_each_case": [r["seconds"] for r in timed], "answer_tokens_per_case": round(mean(r.get("tokens", {}).get("answer", 0) for r in timed)),
                "server_errors": sum("error" in r for r in timed), "no_answer": sum(r["submitted"] is None for r in timed),
                "typical_correction": round(typical, 2), "300_original_cases": hours(300), "100_plain_cases": hours(100, plain), "40_original_cases": hours(40), "40_plain_cases": hours(40, plain)}
    Path("results/larger_model_timing.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    for model, settings in out["models"].items():
        for setting, r in settings.items():
            print(f"{model} {setting:18} 5 cases {r['clock_seconds']:6.0f} s on {'+'.join(r['power'])} | tokens {r['answer_tokens_per_case']:5} | errors {r['server_errors']} no answer {r['no_answer']} | typical x{r['typical_correction']} | "
                  f"300 original {r['300_original_cases']} | 100 plain {r['100_plain_cases']} | 40 original {r['40_original_cases']} | 40 plain {r['40_plain_cases']}")


if __name__ == "__main__":
    main()
