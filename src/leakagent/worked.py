"""First version of worked examples, enough to test training. Milestone 4 will vary them.

Each turn has one sentence about the last answer and one tool call. The sentence uses
only what the tool said, except on plain cases, where the reason comes from the stage
on the timeline card, as the plan asks.
"""

from .cases import _json
from .expert import investigate
from .packed import LeakCase, prompt_of


def _turn(text, tool, **arguments):
    return {"role": "assistant", "content": text, "tool_calls": [{"type": "function", "function": {"name": tool, "arguments": arguments}}]}


def _steps(case):
    """(tool, arguments, the sentence that follows its answer) for every question, then the answer."""
    if case.id.startswith("plain"):
        stage = _json("configs/timeline_cards.json")[case.table]["stages"]
        now = stage[case.moment_step - 1]
        steps, found, reasons = [], [], []
        for c in case.columns:
            place = stage[c.step - 1]
            late = c.step > case.moment_step
            text = f"{c.name} belongs to the step '{place}', which comes after '{now}', so it leaks." if late else f"{c.name} belongs to the step '{place}', which is already reached, so it is fine."
            steps.append(("column_note", {"column": c.name}, text))
            if late:
                found.append(c.name)
                reasons.append(f"{c.name}: known only at '{place}'")
        return steps, found, "; ".join(reasons)
    done, steps = investigate(case), []
    why = dict(r.split(": ", 1) for r in done.transcript[-1][1].split("; ") if ": " in r)
    for call, _ in done.transcript[1:-1]:
        tool, column = call[:-1].split("(")
        steps.append((tool, {"column": column}, f"{column} leaks: {why[column]}." if column in why else f"Nothing late about {column}."))
    return steps, done.submitted, "; ".join(f"{k}: {v}" for k, v in why.items())


def example(case, packed):
    """A full conversation in the form that TRL trains on."""
    import json

    env = LeakCase()
    env.reset(json.dumps(packed))
    steps, found, reasons = _steps(case)
    messages, said = prompt_of(packed) + [_turn("", "list_columns")], ""
    messages.append({"role": "tool", "name": "list_columns", "content": env.list_columns()})
    for tool, arguments, sentence in steps:
        messages += [_turn(said, tool, **arguments), {"role": "tool", "name": tool, "content": getattr(env, tool)(**arguments)}]
        said = sentence
    messages += [_turn(said, "submit", columns=found, reasons=reasons), {"role": "tool", "name": "submit", "content": env.submit(found, reasons)}, {"role": "assistant", "content": "Done."}]
    assert env._questions <= packed["limit"] and env._bad == 0
    return messages
