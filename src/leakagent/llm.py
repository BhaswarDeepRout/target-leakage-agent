"""Rivals 4 and 5: the untrained language model, in one shot and as an agent.

Talks to a local llama.cpp server. Neither prompt is tuned on development answers.
"""

import json
import re
import urllib.request

from .tools import Investigation, limit_of

TASK = """You check tables for target leakage. A column leaks if its value is filled in after the time of prediction, because it would not be known yet when the prediction is made. A column that is already filled in at that time does not leak, however well it predicts. Many tables have no leaking column at all."""

ONE_SHOT = TASK + """
You get the goal and every column with its note, if it has one. Name the leaking columns.
Answer with one line of JSON only, like {"leaks": ["column_a", "column_b"]} or {"leaks": []}."""

ALL_EVIDENCE = TASK + """
You get the goal and, for every column, the answers of these tools:
{tools}
A log is more reliable than a note. Name the leaking columns.
Answer with one line of JSON only, like {{"leaks": ["column_a", "column_b"]}} or {{"leaks": []}}."""

AGENT = TASK + """
Investigate with the tools, then call submit exactly once with the leaking columns, or an empty list if there are none. You may ask at most {limit} questions before you submit. A log is more reliable than a note."""


def _tool(name, description, **parameters):
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": parameters, "required": list(parameters)}}}


COLUMN = {"type": "string", "description": "exact column name"}
TOOLS = [
    _tool("list_columns", "List every column with its type, share blank, and whether it has a note or a log."),
    _tool("column_note", "The data dictionary's description of a column.", column=COLUMN),
    _tool("profile", "Example values, and how values and blanks differ by outcome.", column=COLUMN),
    _tool("strength", "How well a column predicts the outcome alone (AUC).", column=COLUMN),
    _tool("filled_when", "How a column's fill dates compare with named events.", column=COLUMN),
    _tool("compare", "How often two columns match or are blank together.", column_a=COLUMN, column_b=COLUMN),
    _tool("submit", "End the case and name the leaking columns.", columns={"type": "array", "items": {"type": "string"}}, reasons={"type": "string"}),
]


class Server:
    def __init__(self, url="http://127.0.0.1:8091", thinking=False, limit=400, cache=True):
        self.url, self.thinking, self.limit, self.cache = url, thinking, limit, cache
        self.tokens = {"prompt": 0, "answer": 0}

    def chat(self, messages, tools=None):
        body = {"messages": messages, "temperature": 0, "seed": 0, "max_tokens": self.limit, "cache_prompt": self.cache,
                "chat_template_kwargs": {"enable_thinking": self.thinking}}
        if tools:
            body["tools"] = tools
        request = urllib.request.Request(self.url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=7200) as r:
            self.reply = reply = json.load(r)
        self.tokens["prompt"] += reply["usage"]["prompt_tokens"]
        self.tokens["answer"] += reply["usage"]["completion_tokens"]
        return reply["choices"][0]["message"]


EVIDENCE = ("list_columns", "column_note", "filled_when", "profile", "strength")


def one_shot_prompt(case):
    lines = [f"- {c.name}: {c.note or 'no description'}" for c in case.columns]
    return [{"role": "system", "content": ONE_SHOT}, {"role": "user", "content": case.goal + "\nColumns:\n" + "\n".join(lines)}]


def all_evidence_prompt(case):
    """The goal and what five tools answer for every column, word for word."""
    ask = Investigation(case)
    ask._ask = lambda call, answer: answer  # no question limit, as for the rivals
    listed = dict(line.split(": ", 1) for line in ask.list_columns().splitlines())
    about = {t["function"]["name"]: t["function"]["description"] for t in TOOLS}
    lines = [f"- {c.name}\n  list_columns: {listed[c.name]}\n" + "\n".join(f"  {tool}: {getattr(ask, tool)(c.name)}" for tool in EVIDENCE[1:]) for c in case.columns]
    return [{"role": "system", "content": ALL_EVIDENCE.format(tools="\n".join(f"- {t}: {about[t]}" for t in EVIDENCE))}, {"role": "user", "content": case.goal + "\nColumns:\n" + "\n".join(lines)}]


def read_answer(case, text):
    """The submitted columns, or None if the text holds no readable answer."""
    names = {c.name for c in case.columns}
    found = re.findall(r"\{[^{}]*\}", text)
    try:
        return [x for x in json.loads(found[-1])["leaks"] if x in names]
    except (IndexError, KeyError, TypeError, ValueError):
        return None


def one_shot(case, server, prompt=one_shot_prompt):
    text = server.chat(prompt(case))["content"] or ""
    return {"submitted": read_answer(case, text), "questions": 0, "text": text}


def agent(case, server):
    ask, malformed, limit = Investigation(case), 0, limit_of(case)
    messages = [{"role": "system", "content": AGENT.format(limit=limit)}, {"role": "user", "content": case.goal}]
    for _ in range(2 * limit + 6):
        reply = server.chat(messages, TOOLS)
        calls = reply.get("tool_calls") or []
        messages.append({"role": "assistant", "content": reply.get("content") or "", **({"tool_calls": calls} if calls else {})})
        if not calls:
            malformed += 1
            if malformed > 2:
                break
            messages.append({"role": "user", "content": "Call one of the tools. To finish, call submit."})
            continue
        for call in calls:
            name = call["function"]["name"]
            try:
                arguments = json.loads(call["function"]["arguments"] or "{}")
                if name not in {t["function"]["name"] for t in TOOLS}:
                    raise ValueError(name)
                if name == "submit" and isinstance(arguments.get("columns"), str):
                    arguments["columns"] = [x.strip() for x in arguments["columns"].strip("[]").replace('"', "").split(",") if x.strip()]
                answer = getattr(ask, name)(**arguments)
            except (TypeError, ValueError, AttributeError) as error:
                malformed += 1
                answer = f"Malformed call: {error}"
            messages.append({"role": "tool", "tool_call_id": call.get("id", ""), "content": answer})
        if ask.submitted is not None:
            break
    return {"submitted": ask.submitted, "questions": ask.questions, "malformed": malformed, "messages": messages[1:]}
