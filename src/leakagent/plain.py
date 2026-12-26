"""Plain cases: real columns, the published note and nothing about timing.

They look like the real test tables. There is no log and no added sentence, so the
answer has to come from what a column means. See "Milestone 3 rules" in DECISIONS.md.
"""

import random
import re
from collections import Counter

import pandas as pd

from .cases import LOUD, MIN_YES, ROWS, Case, Column, _json, _still_running, table, tables
from .phrases import BANK
from .stats import strength

SMALLEST, LARGEST, NOTE = 9, 20, 300
CAP = 40  # how many plain cases of one training set may show the same real column


def note_of(name, column):
    """The published description, or nothing if the source has none."""
    fixed = _json("configs/plain_columns.json")["notes"].get(name, {"columns": {}})["columns"]
    note = " ".join((fixed.get(column, _json("configs/column_notes.json")[name]["columns"].get(column)) or "").split())
    return note if len(note) <= NOTE else note[: NOTE - 3].rsplit(" ", 1)[0] + "..."


def stages(name):
    """Column -> stage, for real columns of the source that hold enough values to be shown."""
    frame, made_here = table(name), _json("configs/plain_columns.json")["left_out"].get(name, {"columns": []})["columns"]
    return {c: s for c, s in _json("configs/timeline_cards.json")[name]["stage"].items() if c not in made_here and frame[c].notna().sum() >= 5}


def _type(values):
    filled = [v for v in values if v is not None]
    if re.match(r"\d{1,4}[-/]\d{1,2}[-/]\d", str(filled[0])):
        return "date"
    return "number" if pd.to_numeric(pd.Series(filled), errors="coerce").notna().mean() > 0.98 else "category"


def _rows(name, rng, stage):
    """Rows that had reached this stage and were not over yet, where the data shows it."""
    frame = table(name)
    rows = frame[_still_running(name, frame, BANK[name].step_of_card_stage(stage))]
    while True:
        sample = rows.sample(min(ROWS, len(rows)), random_state=rng.randrange(2**31))
        y = sample["outcome"].astype(int).to_numpy()
        if min(y.sum(), len(y) - y.sum()) >= MIN_YES:
            return sample.reset_index(drop=True), y


def _columns(name, chosen, rows, y):
    out, stage = [], stages(name)
    for column in chosen:
        values = [None if pd.isna(v) else v for v in rows[column]]
        if sum(v is not None for v in values) < 5:
            continue
        out.append(Column(column, "outcome column" if column in LOUD.get(name, []) else "original", _type(values), values, stage[column], False,
                          note=note_of(name, column), share_filled=sum(v is not None for v in values) / len(values), strength=strength(values, y)))
    return out


def _case(name, id_, moment, columns, y, seed, **extra):
    info, card = _json("configs/tables.json")[name], _json("configs/timeline_cards.json")[name]
    return Case(id_, name, re.sub(r"\s*\(.*?\)", "", info["title"]), card["outcome"], moment["text"], moment["last_stage"], columns, y, seed=seed, **extra)


def _draw(name, seed, moments, leaks, flips, loud, free):
    """Choose columns for one table and one or two moments. Returns the cases.

    `leaks` says whether a column is filled in after the last moment, `flips` whether one
    is filled in between the two. `free` holds the columns that are still under the cap.
    """
    rng = random.Random(seed)
    first, last = moments[0]["last_stage"], moments[-1]["last_stage"]
    stage, hidden = stages(name), set(LOUD.get(name, []))
    honest = [c for c, s in stage.items() if s <= first and c in free]
    between = [c for c, s in stage.items() if first < s <= last and c in free and c not in hidden]
    late = [c for c, s in stage.items() if s > last and c in free and c not in hidden]
    outcome = [c for c, s in stage.items() if s > last and c in free and c in hidden]
    for group in (honest, between, late, outcome):
        rng.shuffle(group)
    must = between[:1] if flips else []
    if leaks:
        must += outcome[:1] if loud else late[:1]
    if len(must) < flips + leaks or len(honest) < 2:
        return []
    rest = honest + (between[1:] if flips else []) + ([c for c in late if c not in must] if leaks else [])
    size = rng.randint(SMALLEST, max(SMALLEST, min(LARGEST, len(must) + len(rest))))
    keep = honest[:2]  # a table always has something honest to accuse
    others = [c for c in rest if c not in keep]
    rng.shuffle(others)
    chosen = (must + keep + others)[:size]
    rng.shuffle(chosen)
    rows, y = _rows(name, rng, last)
    columns = _columns(name, chosen, rows, y)
    flipping = [c.name for c in columns if first < c.step <= last]
    if flips and not flipping or leaks and not any(c.step > last for c in columns):
        return []
    if len(moments) == 1:
        return [_case(name, seed, moments[0], columns, y, seed)]
    return [_case(name, f"{seed}-{half}", m, columns, y, seed, pair=seed, half=half, flips=flipping) for half, m in (("early", moments[0]), ("late", moments[1]))]


def make_plain(name, count, seed, cap=None):
    """Up to `count` plain cases for one table. Fewer if the cap runs out."""
    card, stage = _json("configs/timeline_cards.json")[name], stages(name)
    hidden, moments = set(LOUD.get(name, [])), card["moments"]
    pick, cases, used, i, misses = random.Random(f"{seed}-{name}-mix"), [], Counter(), 0, 0
    later = [m for m in moments if any(s > m["last_stage"] and c not in hidden for c, s in stage.items())]
    pairs = [(a, b) for a in moments for b in moments if any(a["last_stage"] < s <= b["last_stage"] and c not in hidden for c, s in stage.items())]
    while len(cases) < count and misses < 200:
        free = {c for c in stage if cap is None or used[c] < cap}
        id_, i = f"{seed}-{name}-{'p' if pairs and i % 3 == 0 else 's'}{i}", i + 1
        loud = pick.random() < 1 / 8
        if "-p" in id_ and count - len(cases) >= 2:  # one draw in three is a pair, which makes half of the cases
            free = {c for c in free if cap is None or used[c] < cap - 1}
            pair, wants = pick.choice(pairs), pick.random() < 0.4
            made = _draw(name, id_, pair, leaks=wants and (loud or pair[1] in later), flips=True, loud=loud, free=free)
        else:
            wants = pick.random() >= 0.3
            options = moments if loud or not wants else later
            made = _draw(name, id_, [pick.choice(options or moments)], leaks=wants and bool(loud or later), flips=False, loud=loud, free=free)
        # A case that a cap has made much narrower than the table allows is not useful.
        if not made or cap is not None and len(made[0].columns) < min(SMALLEST, max(3, len(stage) - len(hidden) - 2)):
            misses += 1
            continue
        cases += made
        for case in made:
            used.update(c.name for c in case.columns)
    return cases


def development():
    return [c for name in tables("dev") for c in make_plain(name, 20, "plain-dev-v1")]


def training():
    return [c for name in tables("train") for c in make_plain(name, 200, "plain-train-v1", CAP)]
