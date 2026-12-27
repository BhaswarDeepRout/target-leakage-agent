"""Scores for submitted answers, and intervals that resample whole tables."""

from collections import defaultdict

import numpy as np


def case_score(answer, submitted):
    if submitted is None:
        return 0.0
    submitted = set(submitted)
    if not answer:
        return float(not submitted)
    hit = len(answer & submitted)
    return 2 * hit / (len(answer) + len(submitted))


def evaluate(cases, answers):
    """`answers` maps a case id to (submitted columns or None, questions used)."""
    rows, kinds, pairs = [], defaultdict(list), defaultdict(dict)
    found = leaks = accused = honest = 0
    for case in cases:
        submitted, questions = answers[case.id]
        given = set(submitted or [])
        rows.append((case.table, case_score(case.answer, submitted), questions, bool(case.answer)))
        for c in case.columns:
            if c.name in case.answer:
                leaks += 1
                found += c.name in given
                kinds[c.kind].append(c.name in given)
            else:
                honest += 1
                accused += c.name in given
        for name in case.flips:
            planted = next(c.planted for c in case.columns if c.name == name)
            right = submitted is not None and (name in given) == (name in case.answer)
            pairs[case.table, case.pair, name, planted][case.half] = right
    flips = {k: all(v.values()) for k, v in pairs.items() if len(v) == 2}  # a sample can hold only one half

    def share(planted=None):
        chosen = [v for k, v in flips.items() if planted is None or k[3] == planted]
        return {"score": float(np.mean(chosen)) if chosen else None, "columns": len(chosen), "tables": len({k[0] for k in flips if planted is None or k[3] == planted})}

    by_table = defaultdict(list)
    for table, score, _, _ in rows:
        by_table[table].append(score)
    flip_table = defaultdict(list)
    for k, v in flips.items():
        flip_table[k[0]].append(v)
    return {
        "cases": len(rows), "score": float(np.mean([r[1] for r in rows])), "by_table": {t: float(np.mean(v)) for t, v in by_table.items()},
        "score_when_there_is_a_leak": float(np.mean([r[1] for r in rows if r[3]])), "score_when_there_is_none": float(np.mean([r[1] for r in rows if not r[3]])),
        "leaks_found": found / leaks, "honest_accused": accused / honest, "questions": float(np.mean([r[2] for r in rows])),
        "flip": share(), "flip_planted": share(True), "flip_original": share(False), "flip_by_table": {t: float(np.mean(v)) for t, v in flip_table.items()},
        "leaks_found_by_kind": {k: {"found": float(np.mean(v)), "columns": len(v)} for k, v in sorted(kinds.items())},
        "case_scores": {c.id: r[1] for c, r in zip(cases, rows)},
    }


def interval(by_table, draws=10_000, seed=20261226):
    """95% interval from resampling whole tables. Each table counts the same."""
    values = np.array(list(by_table.values()), float)
    picks = np.random.default_rng(seed).integers(0, len(values), (draws, len(values)))
    low, high = np.quantile(values[picks].mean(axis=1), [0.025, 0.975])
    return float(low), float(high)


def table_of(id_):
    return id_.split("-v1-")[1].rsplit("-", 2 if id_.endswith(("early", "late")) else 1)[0]


def gap(a, b):
    """Difference on the same cases, with a 95% interval that resamples tables."""
    shared, tables = [k for k in a["case_scores"] if k in b["case_scores"]], {}
    for k in shared:
        tables.setdefault(table_of(k), []).append(a["case_scores"][k] - b["case_scores"][k])
    return float(np.mean([a["case_scores"][k] - b["case_scores"][k] for k in shared])), interval({t: float(np.mean(v)) for t, v in tables.items()})
