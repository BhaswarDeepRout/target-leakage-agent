"""Plain cases, frozen files and the training bundle."""

import json
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from leakagent.cases import DATA, LOUD, fingerprint, table  # noqa: E402

if not DATA.exists():
    pytest.skip("data folder not present", allow_module_level=True)
from leakagent.packed import LeakCase, case_score, pack, reward  # noqa: E402
from leakagent.plain import CAP, LARGEST, make_plain  # noqa: E402
from leakagent.tools import Investigation, limit_of  # noqa: E402
from run_rivals import load  # noqa: E402

NOTES, CARDS, PLAIN = (json.loads((ROOT / f"configs/{f}.json").read_text("utf-8")) for f in ("column_notes", "timeline_cards", "plain_columns"))


@pytest.fixture(scope="module")
def plain():
    return load("dev", 20, "plain-dev-v1")[0]


@pytest.fixture(scope="module")
def training():
    return load("train", 200, "plain-train-v1")[0]


def test_frozen_development_cases_did_not_change(plain):
    saved = json.loads((ROOT / "results/case_checksums.json").read_text("utf-8"))
    assert fingerprint(load("dev", 60, "dev-v1")[0]) == saved["original development"]["sha256"] == saved["original development"]["sha256_built_again"]
    assert fingerprint(plain) == saved["plain development"]["sha256"] == saved["plain development"]["sha256_built_again"]


def test_plain_cases_show_only_what_the_source_published(plain, training):
    assert len(plain) == 100
    for case in plain + training:
        assert len(case.columns) <= LARGEST and case.moment in {m["text"] for m in CARDS[case.table]["moments"]}
        for c in case.columns:
            fixed = PLAIN["notes"].get(case.table, {"columns": {}})["columns"]
            source = " ".join((fixed.get(c.name, NOTES[case.table]["columns"].get(c.name)) or "").split())
            assert c.name not in PLAIN["left_out"].get(case.table, {"columns": []})["columns"]
            assert not c.planted and c.log is None and c.name in table(case.table).columns
            assert c.note == source or source.startswith(c.note.removesuffix("...")) and len(c.note) <= 300
            assert (c.name in case.answer) == (CARDS[case.table]["stage"][c.name] > case.moment_step)


def test_no_real_column_is_shown_more_often_than_the_cap(training):
    uses = Counter((case.table, c.name) for case in training for c in case.columns)
    assert max(uses.values()) <= CAP


def test_mix_of_plain_cases(plain, training):
    for cases in (plain, training):
        assert 0.2 <= sum(not c.answer for c in cases) / len(cases) <= 0.4
        assert sum(any(x.name in LOUD.get(c.table, []) for x in c.columns) for c in cases) / len(cases) <= 1 / 8
    for early, late in [(c, d) for c in plain for d in plain if c.half == "early" and d.half == "late" and c.pair == d.pair]:
        assert [c.name for c in early.columns] == [c.name for c in late.columns] and early.flips and early.answer - late.answer == set(early.flips)


def test_locked_tables_cannot_become_plain_cases():
    with pytest.raises(PermissionError):
        make_plain("heart_disease", 1, "no")


def test_test_a_wordings_are_frozen():
    from freeze_test_a_wordings import checksum

    saved = json.loads((ROOT / "results/test_a_wordings.json").read_text("utf-8"))
    assert checksum() == saved["sha256"] and saved["identical_to_a_train_or_development_wording"] == 0


def test_the_bundle_gives_the_same_answers_as_the_tools(plain):
    for case in plain[::25] + load("dev", 60, "dev-v1")[0][::60]:
        packed, ask, env = pack(case), Investigation(case), LeakCase()
        env.reset(json.dumps(packed))
        assert packed["limit"] == limit_of(case)
        for tool in ("column_note", "profile", "strength", "filled_when"):
            assert getattr(env, tool)(case.columns[1].name) == getattr(ask, tool)(case.columns[1].name)
        env.submit(sorted(case.answer))
        assert case_score(packed["answer"], env._submitted) == 1


def test_the_answer_is_never_shown_and_helpers_are_hidden(plain):
    env = LeakCase()
    assert env.reset(json.dumps(pack(plain[0]))) is None
    assert {m for m in dir(LeakCase) if not m.startswith("_")} == {"reset", "list_columns", "column_note", "profile", "strength", "filled_when", "compare", "submit"}


def test_reward(plain):
    case = pack(next(c for c in plain if c.answer))
    env = LeakCase()
    env.reset(json.dumps(case))
    env.list_columns()
    env.profile("no such name")
    env.submit(case["answer"])
    assert reward([env], [[]]) == [pytest.approx(1 - 0.02 - 0.1)]
    env.reset(json.dumps(case))
    assert reward([env], [[]]) == [0]


def test_worked_examples_reach_the_right_answer(plain):
    from leakagent.worked import example

    for case in plain[::20] + load("dev", 60, "dev-v1")[0][::60]:
        messages = example(case, pack(case))
        last = [t["function"] for m in messages for t in m.get("tool_calls", [])][-1]
        assert last["name"] == "submit" and set(last["arguments"]["columns"]) == case.answer


def test_saved_models_gave_identical_answers_in_a_new_session():
    saved = json.loads((ROOT / "results/training_test.json").read_text("utf-8"))
    for name in ("sft", "grpo"):
        assert saved["reload_check"][name]["identical"] and saved["train"][f"score_{name}"]["sha256"] == saved["reload"][f"score_{name}"]["sha256"]
    assert saved["train"]["score_sft"]["sha256"] != saved["train"]["score_grpo"]["sha256"]


def test_no_stop_condition_was_met():
    assert json.loads((ROOT / "results/stop_conditions.json").read_text("utf-8"))["stop"] is False


def test_the_laptop_loop_plays_a_case(plain):
    from leakagent.play import play

    case = pack(next(c for c in plain if c.answer))
    call = lambda name, **a: f'<tool_call>\n{json.dumps({"name": name, "arguments": a})}\n</tool_call>'
    replies = iter([call("list_columns"), "Next.\n" + call("profile", wrong="x"), "<tool_call>\nnot json\n</tool_call>", call("submit", columns=case["answer"], reasons="")])
    done = play(case, lambda messages: next(replies))
    assert done["score"] == 1 and done["questions"] == 1 and len(done["said"]) == 4
    assert play(case, lambda messages: "I am not sure.")["submitted"] is None
