"""Apply the plan's stop conditions to each development slice. Writes results/stop_conditions.json."""

import json
import sys
from pathlib import Path

if __name__ == "__main__":
    read, out = lambda name: json.loads(Path("results", name).read_text("utf-8")), {}
    for kind, rivals, model in (("original", "rivals_dev.json", "llm_dev.json"), ("plain", "rivals_plain.json", "llm_plain.json")):
        cheap = {k: round(v["score"], 4) for k, v in read(rivals).items() if k[0] in "1236"}
        untrained = {k: round(v["score"], 4) for k, v in read(model).items()}
        out[kind] = {"rivals_1_2_3_6": cheap, "untrained_model": untrained, "a_cheap_rival_reaches_0.85": max(cheap.values()) >= 0.85, "the_untrained_model_reaches_0.80": max(untrained.values()) >= 0.80}
    out["plain"]["every_rival_is_below_0.35"] = max([*out["plain"]["rivals_1_2_3_6"].values(), *out["plain"]["untrained_model"].values()]) < 0.35
    out["stop"] = any(v for part in out.values() for k, v in part.items() if isinstance(v, bool))
    Path("results/stop_conditions.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(out, indent=1))
    sys.exit(out["stop"])
