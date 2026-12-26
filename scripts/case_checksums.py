"""Prove that the development cases did not change, and freeze the plain ones.

`before` is taken from the cache file that Milestone 2 scored, `after` from cases built
again now. Writes results/case_checksums.json.
"""

import json
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

from run_rivals import CACHE, build, load
from leakagent.cases import fingerprint, tables

SLICES = {"original development": ("dev", 60, "dev-v1"), "plain development": ("dev", 20, "plain-dev-v1")}

if __name__ == "__main__":
    out = {}
    with ProcessPoolExecutor(5) as pool:
        for label, (split, count, seed) in SLICES.items():
            before = load(split, count, seed)[0]
            after = [c for cases, _ in pool.map(build, [(n, count, seed) for n in tables(split)]) for c in cases]
            built = datetime.fromtimestamp((CACHE / f"{split}-{count}-{seed}.pkl").stat().st_mtime).isoformat(" ", "minutes")
            out[label] = {"cases": len(before), "scored_cases_built": built, "sha256": fingerprint(before), "sha256_built_again": fingerprint(after), "same": fingerprint(before) == fingerprint(after)}
            print(label, out[label])
    Path("results/case_checksums.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
