"""Fix the 20-column parts of the wide real tables with a seed, before anything runs on them.

Reads only column names and labels, never the data. Every labelled column (honest or
leak) appears in exactly one part. Unclear columns are hidden and appear in none.
"""

import json
import random
from pathlib import Path

LIMIT, SEED = 20, 20261226
labels = json.loads(Path("configs/test_b_labels.json").read_text("utf-8"))
parts = {}
for name, table in labels.items():
    columns = [c for c, v in table["columns"].items() if v["label"] != "unclear"]
    random.Random(f"{SEED}-{name}").shuffle(columns)
    count = -(-len(columns) // LIMIT)
    parts[name] = [sorted(columns[i::count]) for i in range(count)]
Path("configs/test_b_parts.json").write_text(json.dumps(parts, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
print({n: [len(p) for p in ps] for n, ps in parts.items()})
