"""Freeze the test A wordings with a checksum. Refuses to replace a frozen file.

The wordings were written by an AI sub-agent that saw only the timeline cards of the
test A tables. This script reads the wordings and the cards, never the tables' data.
"""

import hashlib
import json
import sys
from pathlib import Path

from leakagent.phrases import BANK, load
from leakagent.rivals import stems

SOURCE, FROZEN = Path("configs/test_a_wordings.txt"), Path("results/test_a_wordings.json")


def checksum():
    return hashlib.sha256(SOURCE.read_text("utf-8").replace("\r\n", "\n").encode()).hexdigest()


def shared_words(bank):
    pairs = [bool(stems(m) & stems(e)) for p in bank.values() for n in p.moments for m in p.step(n).moments for e in p.step(n).events]
    return round(sum(pairs) / len(pairs), 4)


if __name__ == "__main__":
    if FROZEN.exists():
        sys.exit("already frozen: " + json.loads(FROZEN.read_text("utf-8"))["sha256"])
    bank, cards = load([SOURCE]), json.loads(Path("configs/timeline_cards.json").read_text("utf-8"))
    wanted = [n for n, t in json.loads(Path("results/tables.json").read_text("utf-8")).items() if t["split"] == "test_a"]
    assert sorted(bank) == sorted(wanted)
    for name, p in bank.items():
        assert [s.card_stage for s in p.steps if s.card_stage] == list(range(1, len(cards[name]["stages"]) + 1)), name
        assert {m["last_stage"] for m in cards[name]["moments"]} <= {p.step(n).card_stage for n in p.moments}, name
        fields = [f[0] for s in p.steps for f in s.fields] + [f[0] for f in p.suspicious + p.totals]
        columns = {c.lower().replace("_", "").replace(" ", "") for c in cards[name]["stage"]}
        assert len(set(fields)) == len(fields) and not {f.replace("_", "") for f in fields} & columns and max(map(len, fields)) <= 20, name
        assert all((len(s.events), len(s.clauses), len(s.fields)) == (2, 4, 4) and len(s.moments) == (4 if s.number in p.moments else 0) for s in p.steps), name
    train_words = {w for p in BANK.values() for s in p.steps for w in s.events + s.clauses + s.moments}
    test_words = [w for p in bank.values() for s in p.steps for w in s.events + s.clauses + s.moments]
    out = {"file": str(SOURCE).replace("\\", "/"), "sha256": checksum(), "frozen_on": "2026-12-27", "written_by": "an AI sub-agent that saw only the timeline cards, not a person", "tables": len(bank),
           "steps": sum(len(p.steps) for p in bank.values()), "wordings": len(test_words), "identical_to_a_train_or_development_wording": sum(w in train_words for w in test_words),
           "goal_and_log_share_a_word": {"test_a": shared_words(bank), "train_and_development": shared_words(BANK)}}
    FROZEN.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(out, indent=1))
