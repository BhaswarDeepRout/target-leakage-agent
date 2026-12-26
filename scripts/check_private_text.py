"""Look for contact details hidden inside text columns of the reduced tables.

Prints only the table, the column and how many rows match, never the text.
"""

import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from fetch_tables import REDUCED  # noqa: E402

PATTERNS = {
    "email": r"[\w.+-]+@[\w-]+\.\w{2,}",
    "phone": r"(?<!\d)(?:\+?1[ .-]?)?\(?\d{3}\)?[ .-]\d{3}[ .-]\d{4}(?!\d)",
    "street address": r"\b\d{1,6}\s+(?:[NSEW]\.?\s+)?[A-Z][\w.']*(?:\s+[A-Z][\w.']*){0,3}\s+"
                      r"(?:Street|St|Avenue|Ave|Road|Rd|Drive|Dr|Blvd|Boulevard|Lane|Ln|Parkway|Pkwy|Highway|Hwy)\b",
    "coordinates": r"-?\d{1,3}\.\d{4,}\s*,\s*-?\d{1,3}\.\d{4,}",
}


def scan():
    found = []
    for path in sorted(REDUCED.glob("*/*.csv.gz")):
        table = pd.read_csv(path, dtype=str)
        for column in table.columns:
            text = table[column].dropna()
            if text.str.len().max() is None or not (text.str.len() > 9).any():
                continue
            for kind, pattern in PATTERNS.items():
                hits = int(text.str.contains(pattern, regex=True, flags=re.I if kind == "street address" else 0).sum())
                if hits:
                    found.append((path.parent.name, path.name[:-7], column, kind, hits))
    return found


if __name__ == "__main__":
    results = scan()
    for row in results:
        print(*row)
    print(len(results), "columns need a look")
