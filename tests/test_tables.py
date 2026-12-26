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
        if entry["sentence"] == "no description in the source":
            assert entry["label"] == "unclear", column
        else:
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


FIELD = re.compile(r"\b\w*[a-z][A-Z][a-z]\w*\b|\b\w+_\w+\b")  # looks like a field name, such as ArrTime or koi_period
LEFTOVER = re.compile(r"\bAnalys(?:is|i)?\b|\bAna$|\d{4}q\(")  # link text of the flight source page
ORDINARY = {"ClinicalTrials", "kWh", "minNm", "at_home", "date_submitted"}


def run_ons(notes):
    """Columns whose note holds another field's name, page leftovers or the start of another note."""
    found = set()
    for column, note in notes.items():
        own = re.sub(r"\W|_", "", column).lower()
        for word in FIELD.findall(note):
            alias = note == word  # the card table's notes are nothing but the field's older name
            if re.sub("_", "", word).lower() != own and word not in ORDINARY and not alias:
                found.add(column)
        if LEFTOVER.search(note) or any(o != column and len(t) >= 20 and note.find(t[:40]) >= 20 for o, t in notes.items()):
            found.add(column)
    return found


@pytest.mark.parametrize("name", NOTES)
def test_no_note_runs_into_another_column(name):
    assert set(NOTES[name]["columns"]) == set(TABLES[name]["columns"])
    assert run_ons(NOTES[name]["columns"]) == set()


def test_the_run_on_check_catches_the_old_flight_notes():
    changes = [c for c in read("results/note_changes.json") if c["table"] == "flight_delays"]
    old = {**NOTES["flight_delays"]["columns"], **{c["column"]: c["before"] for c in changes}}
    assert len(run_ons(old)) == len(changes) == 32


ADVICE = re.compile(r"discard|benchmark purposes|realistic predictive|should only be included|should not be used|leak", re.I)


@pytest.mark.parametrize("name", NOTES)
def test_no_note_gives_modelling_advice_or_a_made_up_placeholder(name):
    for column, note in NOTES[name]["columns"].items():
        assert not ADVICE.search(note), column
        assert not re.search(r"no description|computed for this project|\ufffd|\(name:", note, re.I), column


AUDIT = read("results/label_audit.json")
CHECK = read("results/label_check.json")


def test_audit_hits_are_all_decided_and_only_move_to_unclear():
    moved = set()
    for hit in AUDIT["hits"]:
        assert hit["reason"] and hit["decision"] in {"stays honest", "moved to unclear"}
        if hit["decision"] == "moved to unclear":
            moved.add((hit["table"], hit["column"]))
    assert len(moved) == AUDIT["columns_moved"]
    for table, column in moved:
        if table in CARDS:
            assert column in CARDS[table]["unclear"]
        else:
            assert LABELS[table]["columns"][column]["label"] == "unclear"


def test_hotel_columns_that_both_readers_missed_are_hidden():
    for column in ("adults", "children", "meal", "country", "assigned_room_type", "required_car_parking_spaces"):
        assert LABELS["hotel_bookings"]["columns"][column]["label"] == "unclear"
        assert CHECK["hotel_bookings"]["answers"][column] == ["b", "b"]


def test_parts_of_wide_real_tables_show_every_labelled_column_once():
    parts = read("configs/test_b_parts.json")
    assert set(parts) == set(LABELS)
    for name, groups in parts.items():
        shown = [c for group in groups for c in group]
        assert sorted(shown) == sorted(c for c, v in LABELS[name]["columns"].items() if v["label"] != "unclear")
        assert max(map(len, groups)) <= 20
