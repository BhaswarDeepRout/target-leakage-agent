"""Checks on the table list, the timeline cards and the test B labels.

Tests that need the data folder are skipped when it is not there.
"""

import gzip
import hashlib
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from fetch_tables import NOT_PRIVATE, PRIVATE, REDUCED, SPLITS  # noqa: E402


def read(path):
    return json.loads((ROOT / path).read_text("utf-8"))


TABLES = read("results/tables.json")
INFO = read("configs/tables.json")
CARDS = read("configs/timeline_cards.json")
LABELS = read("configs/test_b_labels.json")
NOTES = read("configs/column_notes.json")
SPLIT = {builder.__name__: split for split, builders in SPLITS.items() for builder in builders}


def words(text):
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def test_every_table_is_in_exactly_one_split():
    names = [builder.__name__ for builders in SPLITS.values() for builder in builders]
    assert len(names) == len(set(names))
    assert SPLIT == {name: t["split"] for name, t in TABLES.items()} == {name: t["split"] for name, t in INFO.items()}


def test_split_sizes():
    sizes = {split: len(builders) for split, builders in SPLITS.items()}
    assert sizes == {"train": 17, "dev": 5, "test_a": 11, "test_b": 13}


def test_related_tables_share_a_side():
    for group in {t["group"] for t in INFO.values() if t.get("group")}:
        sides = {"locked" if t["split"].startswith("test") else t["split"] for t in INFO.values() if t.get("group") == group}
        assert len(sides) == 1, group


def test_every_table_has_a_source_and_a_licence():
    assert all(t["documentation"].startswith("https://") and t["licence"] and t["title"] for t in INFO.values())


def test_no_private_columns():
    for name, table in TABLES.items():
        assert not [c for c in table["columns"] if PRIVATE.search(c) and (name, c) not in NOT_PRIVATE], name


@pytest.mark.parametrize("name", CARDS)
def test_card_covers_every_column_once(name):
    card = CARDS[name]
    assert set(card["stage"]) | set(card["unclear"]) == set(TABLES[name]["columns"])
    assert not set(card["stage"]) & set(card["unclear"])
    assert set(card["stage"].values()) <= set(range(1, len(card["stages"]) + 1))


@pytest.mark.parametrize("name", CARDS)
def test_card_moments_come_before_the_outcome(name):
    card = CARDS[name]
    last = [m["last_stage"] for m in card["moments"]]
    assert last == sorted(set(last)) and last[-1] < len(card["stages"])
    # At every moment something is already known and something is still to come.
    for moment in last:
        assert any(s <= moment for s in card["stage"].values()) and any(s > moment for s in card["stage"].values())


def test_cards_and_labels_cover_the_right_tables():
    assert set(CARDS) == {n for n, s in SPLIT.items() if s != "test_b"}
    assert set(LABELS) == {n for n, s in SPLIT.items() if s == "test_b"}


@pytest.mark.parametrize("name", LABELS)
def test_every_real_column_has_a_label_and_a_sentence_from_the_source(name):
    columns = LABELS[name]["columns"]
    assert set(columns) == set(TABLES[name]["columns"])
    source = words(NOTES[name]["about"] + " " + " ".join(NOTES[name]["columns"].values()))
    for column, entry in columns.items():
        assert entry["label"] in {"honest", "leak", "unclear"}
        assert entry["sentence"] and words(entry["sentence"]) in source, column


def test_enough_leaky_and_clean_real_tables():
    leaky = {n for n, t in LABELS.items() if any(c["label"] == "leak" for c in t["columns"].values())}
    assert len(leaky) >= 8 and len(set(LABELS) - leaky) >= 4
    assert sum(LABELS[n].get("relies_on_follow_up_time", False) for n in leaky) <= 2


@pytest.mark.parametrize("name", TABLES)
def test_reduced_file_matches_its_checksum(name):
    path = REDUCED / TABLES[name]["split"] / f"{name}.csv.gz"
    if not path.exists():
        pytest.skip("data folder not present")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == TABLES[name]["sha256"]
    with gzip.open(path, "rt", encoding="utf-8") as f:
        header = f.readline()
    assert header.count(",") >= len(TABLES[name]["columns"])
    assert TABLES[name]["rows"] <= 20_000
