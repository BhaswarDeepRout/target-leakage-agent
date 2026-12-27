"""Merge a LoRA adapter into Qwen3-1.7B and convert it to 8-bit GGUF. Private Kaggle CPU session, no GPU.

Uses the converter from the same llama.cpp release that runs on the laptop. Also writes the
training chat template and the token ids of a few prompts, so that the laptop can check that
it builds exactly the same text.
"""

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

ADAPTER = "adapter_grpo"  # the final Milestone 3 model, after both training types
MODEL, REVISION = "Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"  # Apache 2.0
RELEASE, COMMIT = "b13721", "9835ebd03ce75497e8c6ab04397d1ef4a5c47ebe"
PINS = ["trl==1.17.1", "transformers==5.27.1", "peft==0.22.0"]
OUT, WORK, START = Path("/kaggle/working"), Path("/tmp/merge"), time.time()
WORK.mkdir(exist_ok=True)
run = lambda *command: subprocess.run([str(c) for c in command], check=True)
run(sys.executable, "-m", "pip", "install", "-q", *PINS)
run("git", "clone", "-q", "--depth", "1", "--branch", RELEASE, "https://github.com/ggml-org/llama.cpp", WORK / "llama.cpp")
assert subprocess.check_output(["git", "-C", str(WORK / "llama.cpp"), "rev-parse", "HEAD"], text=True).strip() == COMMIT

import torch  # noqa: E402
from peft import PeftModel  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402
from transformers.utils import get_json_schema  # noqa: E402
from trl.chat_template_utils import get_training_chat_template  # noqa: E402

assert not torch.cuda.is_available(), "this session should not use a GPU"
folder = next(Path("/kaggle/input").rglob(ADAPTER))
tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
tokenizer.chat_template = get_training_chat_template(tokenizer)
model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.float32), folder).merge_and_unload()
assert all(bool(torch.isfinite(p).all()) for p in model.parameters())
model.save_pretrained(WORK / "merged")
tokenizer.save_pretrained(WORK / "merged")
name = OUT / f"tla-{ADAPTER.replace('adapter_', '')}-Q8_0.gguf"
run(sys.executable, WORK / "llama.cpp" / "convert_hf_to_gguf.py", WORK / "merged", "--outtype", "q8_0", "--outfile", name)

data = next(Path("/kaggle/input").rglob("packed.py")).parent
sys.path.insert(0, str(data))
from packed import TOOLS, LeakCase, prompt_of  # noqa: E402

schemas = [get_json_schema(getattr(LeakCase(), t.__name__)) for t in TOOLS]
cases = [json.loads(line) for line in (data / "dev.jsonl").read_text("utf-8").splitlines()]
prompts = {c["id"]: tokenizer.apply_chat_template(prompt_of(c), tools=schemas, add_generation_prompt=True, enable_thinking=False, tokenize=False) for c in cases}
(OUT / "chat_template.jinja").write_text(tokenizer.chat_template, encoding="utf-8")
digest = hashlib.sha256()
with open(name, "rb") as f:
    while block := f.read(2**24):
        digest.update(block)
report = {"adapter": ADAPTER, "adapter_sha256": hashlib.sha256((folder / "adapter_model.safetensors").read_bytes()).hexdigest(), "model": MODEL, "revision": REVISION, "llama.cpp": RELEASE,
          "file": name.name, "bytes": name.stat().st_size, "sha256": digest.hexdigest(), "template_sha256": hashlib.sha256(tokenizer.chat_template.encode()).hexdigest(),
          "first_prompts": {k: {"sha256": hashlib.sha256(v.encode()).hexdigest(), "tokens": len(tokenizer(v, add_special_tokens=False)["input_ids"])} for k, v in prompts.items()}, "seconds": round(time.time() - START)}
(OUT / "report_convert.json").write_text(json.dumps(report, indent=1))
print(json.dumps({k: v for k, v in report.items() if k != "first_prompts"}, indent=1))
