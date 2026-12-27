"""Let a trained model investigate packed cases on the laptop, with llama.cpp.

The loop, the limits and the text are the same as `score` in notebooks/try_training.py.
The chat text is built here with the training template and sent as it is, so the server
cannot format it in another way.
"""

import json
import re
import urllib.request

from .packed import TOOLS, LeakCase, case_score, prompt_of

NAMES, LONGEST = {t.__name__ for t in TOOLS}, 400  # the longest reply, in tokens


class Writer:
    """Builds the chat text and asks a local llama.cpp server for the next reply, always the likeliest one."""

    def __init__(self, tokenizer_folder, template, url):
        from transformers import AutoTokenizer
        from transformers.utils import get_json_schema

        self.tokenizer, self.url = AutoTokenizer.from_pretrained(tokenizer_folder), url
        self.tokenizer.chat_template = template
        self.schemas = [get_json_schema(getattr(LeakCase(), t.__name__)) for t in TOOLS]

    def text(self, messages):
        return self.tokenizer.apply_chat_template(messages, tools=self.schemas, add_generation_prompt=True, enable_thinking=False, tokenize=False)

    def __call__(self, messages):
        body = {"prompt": self.tokenizer(self.text(messages), add_special_tokens=False)["input_ids"], "n_predict": LONGEST, "temperature": 0, "top_k": 1, "seed": 0, "cache_prompt": True, "return_tokens": True}
        request = urllib.request.Request(self.url + "/completion", json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=900) as r:
            return self.tokenizer.decode(json.load(r)["tokens"], skip_special_tokens=True).strip()


def play(case, write):
    """One full investigation. Returns the same fields as the Kaggle scorer."""
    env, messages, said = LeakCase(), prompt_of(case), []
    env.reset(json.dumps(case))
    for _ in range(2 * case["limit"]):
        text = write(messages)
        said.append(text)
        calls = []
        for block in re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", text, re.S):
            try:
                call = json.loads(block)
                calls.append((call["name"], dict(call["arguments"])))
            except (ValueError, KeyError, TypeError):
                calls.append((None, {}))
        messages.append({"role": "assistant", "content": text.split("<tool_call>")[0].strip(), "tool_calls": [{"type": "function", "function": {"name": n, "arguments": a}} for n, a in calls if n]})
        for name, arguments in calls:
            try:
                if name not in NAMES:
                    raise ValueError("no such tool")
                answer = getattr(env, name)(**arguments)
            except (TypeError, ValueError) as error:
                answer = f"Malformed call: {error}"
            messages.append({"role": "tool", "name": str(name), "content": answer})
        if not calls or env._submitted is not None:
            break
    return {"id": case["id"], "kind": case["kind"], "submitted": env._submitted, "questions": env._questions, "score": case_score(case["answer"], env._submitted), "said": said}
