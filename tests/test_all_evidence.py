"""The "one shot, all evidence" prompt holds exactly what the tools answer, and nothing more."""

import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from run_rivals import load  # noqa: E402

from leakagent.llm import EVIDENCE, ONE_SHOT, all_evidence_prompt, one_shot_prompt  # noqa: E402
from leakagent.tools import Investigation  # noqa: E402


@pytest.fixture(scope="module")
def cases():
    return load("dev", 60, "dev-v1")[0]


def test_every_line_is_a_tool_answer(cases):
    for case in cases[::15]:
        ask = Investigation(case)
        ask._limit = 10**6
        listed = ask.list_columns().splitlines()
        want = [case.goal, "Columns:"]
        for c, line in zip(case.columns, listed):
            want += [f"- {c.name}", "  list_columns: " + line.split(": ", 1)[1], *(f"  {t}: {getattr(ask, t)(c.name)}" for t in EVIDENCE[1:])]
        assert all_evidence_prompt(case)[1]["content"].split("\n") == "\n".join(want).split("\n")


def test_the_answer_does_not_change_the_prompt(cases):
    case = next(c for c in cases if c.answer)
    honest = replace(case, columns=[replace(c, step=0) for c in case.columns])  # the same case with every leak relabelled
    assert case.answer and not honest.answer
    assert all_evidence_prompt(honest) == all_evidence_prompt(case)


def test_the_first_one_shot_prompt_did_not_change(cases):
    case = cases[0]
    lines = [f"- {c.name}: {c.note or 'no description'}" for c in case.columns]
    assert one_shot_prompt(case) == [{"role": "system", "content": ONE_SHOT}, {"role": "user", "content": case.goal + "\nColumns:\n" + "\n".join(lines)}]
    old = subprocess.run(["git", "show", "1045aff:src/leakagent/llm.py"], cwd=ROOT, capture_output=True, text=True, encoding="utf-8").stdout
    if old:  # a shallow copy of the repo may not have that commit
        assert ONE_SHOT.split("\n", 1)[1] in old
