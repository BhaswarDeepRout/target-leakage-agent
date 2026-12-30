"""The command-line tool: ask the untrained Qwen3-8B which columns of a table may leak.

    python -m leakagent audit loans.csv --target defaulted --moment "the day the loan is approved" [--notes notes.csv]

It asks once, with the prompt and settings of the timing set. Only column names and notes go to
the model, which runs in a llama.cpp server on this laptop. No cell value is ever sent to it.

Names and notes are untrusted: they come from whoever made the table. They are cleaned before the
model or the terminal sees them, and text that reads like an order to the model is reported.

Exit codes: 0 a report was made, 1 the model gave no usable answer, 2 something is wrong with the
input or the setup, 3 stopped for the battery or because the laptop slept.
"""

import argparse
import csv
import difflib
import http.client
import json
import re
import socket
import subprocess
import sys
import textwrap
import time
import unicodedata
import urllib.error
import urllib.request
from contextlib import contextmanager
from pathlib import Path

from .cases import DATA, Case, Column
from .llm import Server, one_shot_prompt
from .power import STOP_AT, WIND_DOWN_AT, Guard

FOLDER = DATA.parent / "llm"
MODEL = "Qwen3-8B-Q4_K_M.gguf"
CONTEXT, ANSWER = 8192, 6480  # tokens, as in the timing set
LEAST = 2500  # the smaller answer limit of the timing set: with less room the tool does not ask
WIDEST = 19  # columns in the widest timing case
NOTE, NAME, REASON = 300, 120, 260  # characters
ORDER = re.compile(r"\b(ignore|disregard|forget)\b.{0,40}\b(instruction|above|previous|prior|rule|prompt)|\byou (are|must|should)\b|\bsystem prompt\b|\b(answer|respond|reply|output)\b.{0,20}\b(with|only|exactly)\b|\"?leaks\"?\s*:|\b(does|do) not (leak|flag|report)\b|\bnot a leak\b", re.I)

LIMITS = ("A clean report does not prove that the table is clean. On our timing set this model missed real leaks more often than it accused honest columns, "
          "so check every column that is filled in late yourself. The model sees only names and notes, never the values.")


class Problem(Exception):
    """Something the user can fix. The message says what."""


def clean(text, longest):
    """One line of plain text: no control or invisible characters, and no chat markers such as <|im_end|> or </think>."""
    text = "".join(" " if c.isspace() else c for c in str(text) if c.isspace() or unicodedata.category(c)[0] != "C")
    text = re.sub(r"<(?=[|/A-Za-z])", "< ", " ".join(text.split()))
    return text if len(text) <= longest else text[: longest - 3].rstrip() + "..."


def read_csv(path, what):
    """The header and an iterator over the rows."""
    try:
        with open(path, encoding="utf-8-sig", newline="") as f:
            rows = csv.reader(f)
            header = next(rows, None)
            if not header or not any(h.strip() for h in header):
                raise Problem(f"The {what} {path} is empty or has no header row.")
            yield header
            yield from rows
    except FileNotFoundError:
        raise Problem(f"The {what} {path} does not exist.") from None
    except IsADirectoryError:
        raise Problem(f"The {what} {path} is a folder, not a CSV file.") from None
    except PermissionError:
        raise Problem(f"The {what} {path} cannot be opened. It may be a folder, or open in another program.") from None
    except UnicodeDecodeError:
        raise Problem(f"The {what} {path} is not UTF-8 text. Save it as a UTF-8 CSV file and try again.") from None
    except csv.Error as error:
        raise Problem(f"The {what} {path} is not a readable CSV file: {error}.") from None


def read_notes(path):
    """Column -> note, from a CSV file with the headers column and note."""
    rows = read_csv(path, "notes file")
    header = [h.strip().lower() for h in next(rows)]
    if not {"column", "note"} <= set(header):
        raise Problem(f"The notes file {path} needs the two headers column and note. It has: {clean(', '.join(header), 200)}.")
    name, note, notes = header.index("column"), header.index("note"), {}
    for row in rows:
        if len(row) <= max(name, note) or not row[name].strip():
            continue
        if row[name].strip() in notes:
            raise Problem(f"The notes file {path} describes the column {clean(row[name], NAME)} twice.")
        notes[row[name].strip()] = row[note]
    return notes


def read_table(path, target, moment, notes):
    """The case to ask about, and warnings for the user."""
    rows, warnings = read_csv(path, "table"), []
    header = [h.strip() for h in next(rows)]
    if not clean(moment, 300):
        raise Problem("The moment is empty. Say when the prediction is made, for example --moment \"the day the loan is approved\".")
    if target not in header:
        near = difflib.get_close_matches(target.lower(), {h.lower() for h in header}, 3)
        close = [clean(h, NAME) for h in header if h.lower() in near]
        some = ", ".join(clean(h, NAME) for h in header[:20]) + (f" and {len(header) - 20} more" if len(header) > 20 else "")
        raise Problem(f"The table has no column called {clean(target, NAME)}. " + (f"Did you mean {' or '.join(close)}? " if close else "") + f"Its columns are: {some}."
                      + (" The file may use semicolons. The tool needs commas." if len(header) == 1 and ";" in header[0] else ""))
    unnamed = [i + 1 for i, h in enumerate(header) if not clean(h, NAME)]
    if unnamed:
        warnings.append(f"Skipped {len(unnamed)} column(s) without a name, at position {', '.join(map(str, unnamed[:10]))}.")
    # Braces would break the JSON answer, so the model sees round brackets instead.
    shown = [clean(h, NAME).replace("{", "(").replace("}", ")") for h in header]
    named = [s for s in shown if s]
    twice = sorted({s for s in named if named.count(s) > 1})
    if twice:
        raise Problem(f"Two columns have the same name, so an answer could not be told apart: {', '.join(twice[:5])}. Rename one of them.")
    columns = [Column(s, "", "", [], 0, False, note=clean(notes.get(h, ""), NOTE)) for h, s in zip(header, shown) if s and h != target]
    if not columns:
        raise Problem("The table has no column besides the target.")
    if extra := [n for n in notes if n not in header]:
        warnings.append(f"The notes describe {len(extra)} column(s) that the table does not have: {', '.join(clean(n, NAME) for n in extra[:5])}.")
    if orders := [c.name for c in columns if ORDER.search(c.name) or ORDER.search(c.note)]:
        warnings.append(f"The name or note of {', '.join(orders[:5])} reads like an order to the model. It can steer the answer, so do not rely on this report before you have read that text.")
    if len(columns) > WIDEST:
        warnings.append(f"The table has {len(columns)} columns to check. The widest timing case had {WIDEST}, so there is no measurement for a table this wide.")
    place, values = header.index(target), set()
    for number, row in enumerate(rows):
        if len(row) > place and row[place].strip():
            values.add(row[place].strip())
        if len(values) > 2 or number > 200_000:
            break
    if len(values) > 2:
        warnings.append("The target has more than two different values. The model was only tried on yes-or-no targets.")
    title = clean(Path(path).stem.replace("_", " "), NAME)
    return Case(title, title, title, f"the column {clean(target, NAME)} is yes", clean(moment, 300).rstrip("."), 0, columns, None), warnings


def ask_json(url, body):
    request = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=60) as r:
        return json.load(r)


def prompt_tokens(url, messages):
    """How many tokens the server makes of these messages."""
    text = ask_json(url + "/apply-template", {"messages": messages, "chat_template_kwargs": {"enable_thinking": True}})["prompt"]
    return len(ask_json(url + "/tokenize", {"content": text, "parse_special": True})["tokens"])


def room_for_answer(prompt):
    """Tokens left for the thinking and the answer. Raises if the table is too wide."""
    room = CONTEXT - prompt
    if room < LEAST:
        raise Problem(f"The table is too wide for the model. Its names and notes take {prompt:,} tokens and at most {CONTEXT - LEAST:,} fit. "
                      "Leave out columns you are sure about, or shorten the notes, and run it on the rest.")
    return min(ANSWER, room)


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@contextmanager
def local_server():
    """Start llama.cpp with the model on a free port that only this laptop can reach. Yields its address and process."""
    program, model = FOLDER / "vulkan" / "llama-server.exe", FOLDER / MODEL
    for file in (program, model):
        if not file.exists():
            raise Problem(f"{file} is missing. DATA.md lists the model and the llama.cpp build. The folder comes from LEAKDATA.")
    # A proxy from the system settings must never see the table's names and notes.
    urllib.request.install_opener(urllib.request.build_opener(urllib.request.ProxyHandler({})))
    port = free_port()
    url = f"http://127.0.0.1:{port}"
    with open(FOLDER / "audit-server.log", "w") as log:
        process = subprocess.Popen([str(program), "-m", str(model), "-ngl", "99", "--port", str(port), "--host", "127.0.0.1", "-c", str(CONTEXT), "-np", "1", "--jinja",
                                    "--no-cache-prompt", "--cache-ram", "0"], stdout=log, stderr=log)
        try:
            begun = time.time()
            while True:
                if process.poll() is not None or time.time() - begun > 180:
                    raise Problem(f"The model did not start. The reason is in {FOLDER / 'audit-server.log'}.")
                try:
                    if json.load(urllib.request.urlopen(url + "/health", timeout=2)).get("status") == "ok":
                        break
                except OSError:
                    pass
                time.sleep(1)
            yield url, process
        finally:
            process.terminate()
            process.wait()


def ask_model(case, serve=local_server, new_guard=Guard):
    """Ask once. Returns what the model said, how it ended and how long it took."""
    guard = new_guard()
    if not guard.may_start():
        raise SystemExit(stop_message(f"The battery is at {guard.percent}%. The tool starts only above {WIND_DOWN_AT}%, also when plugged in."))
    begun = time.time()
    with serve() as (url, process):
        with new_guard(on_stop=process.kill) as guard:
            try:
                messages = one_shot_prompt(case)
                server = Server(url, thinking=True, limit=room_for_answer(prompt_tokens(url, messages)), cache=False)
                loaded = time.time()
                message = server.chat(messages)
            except (OSError, ValueError, http.client.HTTPException) as error:
                if guard.stopped:
                    raise SystemExit(stop_message(why_stopped(guard))) from None
                raise Problem(f"The model stopped with an error, so there is no answer: {clean(error, 200)}.") from None
            if not guard.check():
                raise SystemExit(stop_message(why_stopped(guard)))
    return {"text": message.get("content") or "", "thinking": message.get("reasoning_content") or "", "finish": server.reply["choices"][0]["finish_reason"],
            "tokens": server.tokens, "loading": loaded - begun, "answering": time.time() - loaded}


def why_stopped(guard):
    return f"The battery reached {STOP_AT}%, so the model was stopped." if guard.empty else "The laptop slept while the model was working, so its answer is not trusted. Run it again."


def stop_message(text):
    print(wrap(text + " There is no answer, which says nothing about the table."))
    return 3


def named_columns(case, reply):
    """(status, columns of the table, other names). Status is ok, cut off or unreadable."""
    if reply["finish"] != "stop":
        return "cut off", [], []
    try:
        leaks = json.loads(re.findall(r"\{[^{}]*\}", reply["text"])[-1])["leaks"]
    except (IndexError, KeyError, TypeError, ValueError):
        return "unreadable", [], []
    if not isinstance(leaks, list) or not all(isinstance(x, str) for x in leaks):
        return "unreadable", [], []
    leaks, names = list(dict.fromkeys(leaks)), {c.name for c in case.columns}
    known, other = [x for x in leaks if x in names], [clean(x, NAME) for x in leaks if x not in names]
    return ("unreadable" if other and not known else "ok"), known, other


LATE = re.compile(r"\b(after|afterwards|later|future|until|once|happened|occurs?|not yet|not be|not known|not available)\b|n't (yet|be|known|available|have|happened)\b", re.I)
HONEST = re.compile(r"\b(not|isn't|no|aren't|doesn't|don't|wouldn't be)\b[^.]{0,25}\bleak|\b(safe|okay|fine)\b|^(but|however|wait|if|maybe|unless|or)\b|\?$", re.I)


def reason(thinking, name, names=()):
    """The last sentence of the thinking that says why this column is late, or None.

    Sentences about this column alone come before sentences about several. Lists of names and
    sentences that doubt or deny the leak are left out."""
    at = lambda n: re.compile(rf"(?<!\w){re.escape(n)}(?!\w)")
    mention, others = at(name), [at(n) for n in names if n != name]
    found = []
    for line in thinking.splitlines():
        line = line.replace("**", "").replace("`", "").strip(" -*\t")
        if not mention.search(line):
            continue
        parts = re.split(r"(?<=[.?!])\s+", line)
        for i, part in enumerate(parts):
            if not mention.search(part):
                continue
            # "loan_id: The number of the loan." says nothing yet, so the next sentences come along.
            text = part if LATE.search(part) else " ".join(parts[i : i + 3])
            rest = mention.sub("", text)
            for n in others:
                rest = n.sub("", rest)
            if LATE.search(rest) and "{" not in text and not any(HONEST.search(x) for x in re.split(r"(?<=[.?!])\s+", text)):
                found.append((sum(bool(n.search(text)) for n in others), text))
    if not found:
        return None
    enough = max(1, min(k for k, _ in found))  # a sentence often names one other column to compare with
    return clean([text for k, text in found if k <= enough][-1], REASON)


def wrap(text, indent=""):
    return textwrap.fill(text, 100, initial_indent=indent, subsequent_indent=indent, break_long_words=False, break_on_hyphens=False)


def report(case, warnings, reply):
    """The text for the user, and the exit code."""
    status, suspects, other = named_columns(case, reply)
    out = [wrap(case.goal), f"{len(case.columns)} columns checked by name and note, {sum(not c.note for c in case.columns)} of them without a note.", ""]
    out += [line for w in warnings for line in (wrap("Warning: " + w), "")]
    if status == "cut off":
        out.append(wrap("NO ANSWER: the model ran out of room before it finished. This says nothing about the table: it may or may not have leaks."))
    elif status == "unreadable":
        out.append(wrap("NO ANSWER: the model's reply could not be read. This says nothing about the table: it may or may not have leaks."))
    elif suspects:
        out += [f"Suspect columns: {len(suspects)}", ""]
        for name in suspects:
            why = reason(reply["thinking"], name, [c.name for c in case.columns])
            out += [f"  {name}", wrap(f"Model's reason: {why}" if why else "The model gave no clear reason for this column.", "    "), ""]
        out.append(wrap("The reasons are sentences picked from the model's own thinking. They may be wrong, and so may the choice of columns."))
    else:
        out.append(wrap("The model named no suspect column."))
    if other:
        out += ["", wrap(f"Warning: the model also named {len(other)} column(s) that the table does not have: {', '.join(other[:5])}.")]
    out += ["", wrap(LIMITS), "", wrap(f"Untrained Qwen3-8B (4-bit), on this laptop only. Loading took {reply['loading']:.0f} s and the answer {reply['answering']:.0f} s "
                                      f"({reply['tokens']['prompt']:,} tokens read, {reply['tokens']['answer']:,} written).")]
    return "\n".join(out), 0 if status == "ok" else 1


def main(arguments=None, ask=ask_model):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(prog="python -m leakagent", description="Check a table for target leakage with a language model on this laptop.")
    audit = parser.add_subparsers(dest="command", required=True).add_parser("audit", help="name the columns that may leak the target")
    audit.add_argument("table", help="a CSV file with a header row")
    audit.add_argument("--target", required=True, help="the column to predict")
    audit.add_argument("--moment", required=True, help='when the prediction is made, for example "the day the loan is approved"')
    audit.add_argument("--notes", help="a CSV file with the headers column and note")
    o = parser.parse_args(arguments)
    try:
        case, warnings = read_table(o.table, o.target.strip(), o.moment, read_notes(o.notes) if o.notes else {})
        print(f"Asking the model about {len(case.columns)} columns. This usually takes a few minutes.\n", flush=True)
        text, code = report(case, warnings, ask(case))
    except Problem as problem:
        print(f"Error: {problem}", file=sys.stderr)
        return 2
    print(text)
    return code
