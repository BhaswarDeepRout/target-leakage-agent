"""Checks on the cases, the tools, the scripted expert and the shortcuts.

Skipped when the data folder is not there. Uses train and development tables only.
"""

import json
import re
import sys
from dataclasses import replace
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from leakagent import cases as build  # noqa: E402
from leakagent.expert import investigate  # noqa: E402
from leakagent.phrases import BANK  # noqa: E402
from leakagent.score import case_score, evaluate  # noqa: E402
from leakagent.tools import LIMIT, Investigation  # noqa: E402

if not build.DATA.exists():
    pytest.skip("data folder not present", allow_module_level=True)

TOOLS = ("column_note", "profile", "strength", "filled_when")


@pytest.fixture(scope="module")
def dev():
    from run_rivals import load

    return load("dev", 60, "dev-v1")


@pytest.fixture(scope="module")
def shortcuts(dev):
    from leakagent.shortcuts import run
    from run_rivals import load

    train_cases, train = load("train", 300, "train-v1")
    return run(train, dev[1], train_cases, dev[0])


def everything(case):
    """Every tool answer about every column, without the question limit."""
    ask = Investigation(case)
    ask._ask = lambda call, answer: answer
    return [ask.list_columns()] + [getattr(ask, tool)(c.name) for c in case.columns for tool in TOOLS]


def test_same_seed_same_case():
    first, second = (build.make_pair("rail_crossings", "again") for _ in range(2))
    assert [c.goal for c in first] == [c.goal for c in second] and everything(first[0]) == everything(second[0])


def test_the_halves_of_a_pair_differ_only_in_the_goal(dev):
    halves = {}
    for case in dev[0]:
        if case.pair and case.half:
            halves.setdefault(case.pair, []).append(case)
    assert len(halves) >= 90
    for early, late in list(halves.values())[:30]:
        assert everything(early) == everything(late) and early.goal != late.goal
        assert early.flips and early.answer - late.answer == set(early.flips) and late.answer <= early.answer


def test_the_mix_of_cases(dev):
    cases = dev[0]
    assert len(cases) == 300
    assert sum(c.pair is not None for c in cases) / 300 >= 0.5
    assert 0.25 <= sum(not c.answer for c in cases) / 300 <= 0.35
    assert all(9 <= len(c.columns) <= 11 for c in cases)
    for case in cases:
        planted = [c for c in case.columns if c.planted]
        leaks = [c for c in planted if c.name in case.answer]
        assert len(planted) - len(leaks) >= len(leaks)  # a decoy for every planted leak


def test_answers_state_facts_and_stay_short(dev):
    verdict = re.compile(r"\bleak|\bstage\b|\bhonest\b|\bplanted\b|time of prediction", re.I)
    for case in dev[0][::5]:
        listing, *answers = everything(case)
        assert not verdict.search(listing)
        for answer in answers:
            assert not verdict.search(answer), answer
            assert len(answer) <= 480, answer  # about 120 tokens


def test_no_future_totals_outside_the_locked_test(dev):
    from run_rivals import load

    assert not [c for case in dev[0] + load("train", 300, "train-v1")[0] for c in case.columns if c.kind == "future total"]


@pytest.mark.parametrize("name", ["heart_disease", "purchase_orders", "hotel_bookings"])
def test_locked_tables_cannot_be_opened(name):
    with pytest.raises(PermissionError):
        build.table(name)


def test_question_limit():
    case = build.make_single("uk_collisions", "limit")[0]
    for columns, limit in ((9, 12), (10, 12), (11, 13), (20, 22)):
        ask = Investigation(replace(case, columns=(case.columns * 3)[:columns]))
        for _ in range(limit):
            ask.list_columns()
        assert ask.list_columns().startswith("No questions left") and ask.questions == limit


def test_goal_and_log_use_different_words():
    from leakagent.rivals import stems

    shared = [bool(stems(m) & stems(e)) for p in BANK.values() for n in p.moments for m in p.step(n).moments for e in p.step(n).events]
    assert sum(shared) / len(shared) <= 0.20


def test_scores():
    assert case_score({"a", "b"}, ["a"]) == pytest.approx(2 / 3)
    assert case_score(set(), []) == 1 and case_score(set(), ["a"]) == 0 and case_score({"a"}, None) == 0


def test_the_scripted_expert_solves_the_cases(dev):
    done = {c.id: investigate(c) for c in dev[0]}
    result = evaluate(dev[0], {k: (v.submitted, v.questions) for k, v in done.items()})
    assert result["score"] >= 0.95 and result["flip"]["score"] >= 0.95
    assert max(v.questions for v in done.values()) <= LIMIT


def test_shortcut_without_the_goal(shortcuts):
    assert 0.45 <= shortcuts["without the goal, flipping columns"]["auc"] <= 0.55


def test_shortcut_style_position_and_name_length(shortcuts):
    assert shortcuts["note style, position and name length"]["auc"] <= 0.60


def test_shortcut_planted_or_real(shortcuts):
    assert shortcuts["planted or real"]["auc"] <= 0.60


def test_saved_shortcut_checks_all_passed():
    assert all(r["passed"] for r in json.loads((ROOT / "results/shortcut_checks.json").read_text("utf-8")).values())


def test_a_flip_needs_both_halves_of_the_pair():
    early, late = build.make_pair("uk_collisions", "dev-v1-uk_collisions-p17")
    right = {c.id: (sorted(c.answer), 0) for c in (early, late)}
    both, half = evaluate([early, late], right), evaluate([early], right)
    assert both["flip"] == {"score": 1.0, "columns": len(early.flips), "tables": 1}
    assert half["flip"] == {"score": None, "columns": 0, "tables": 0}
