"""Milestone 3: does training work on a Kaggle T4? Runs as a private Kaggle script.

MODE "train": a few steps of supervised training, then a few of reinforcement learning.
It measures speed and memory, saves both adapters and scores 20 development cases with
the models still in memory.
MODE "reload": a new session loads the saved adapters and scores the same 20 cases.
The scores only show that the machinery works. They say nothing about a trained agent.
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

MODE = "train"
PINS = ["trl==1.17.1", "transformers==5.27.1", "peft==0.22.0", "accelerate==1.16.0", "datasets==5.2.0"]
MODEL, REVISION = "Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"  # Apache 2.0
SFT_STEPS, SFT_BATCH, RL_STEPS, RL_CASES, RL_TRIES = 30, 4, 4, 2, 4
OUT, SEED = Path("/kaggle/working"), 20261227
IN = Path("/kaggle/input")
START = time.time()
REHEARSAL = os.environ.get("TLA_REHEARSAL")  # a folder: run on a laptop CPU with a tiny random model, to find bugs without GPU time
if REHEARSAL:
    MODE, MODEL, REVISION = os.environ["TLA_MODE"], str(Path(REHEARSAL) / "model"), None
    OUT, IN, SFT_STEPS, RL_STEPS = Path(REHEARSAL) / "out", Path(REHEARSAL), 3, 1
    OUT.mkdir(exist_ok=True)

os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # one card, so that the timing is per card
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["TRL_EXPERIMENTAL_SILENCE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
if not REHEARSAL:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *PINS], check=True)

import gc  # noqa: E402
import hashlib  # noqa: E402
import importlib.metadata as versions  # noqa: E402
import re  # noqa: E402

import torch  # noqa: E402

DATA = next(IN.rglob("packed.py")).parent
sys.path.insert(0, str(DATA))
from packed import TOOLS, LeakCase, case_score, prompt_of, reward  # noqa: E402

from peft import LoraConfig, PeftModel, get_peft_model  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback, set_seed  # noqa: E402
from transformers.utils import get_json_schema  # noqa: E402
from trl.chat_template_utils import get_training_chat_template  # noqa: E402

DEVICE = "cpu" if REHEARSAL else "cuda"
report = {"mode": MODE, "model": MODEL, "revision": REVISION, "gpu": None if REHEARSAL else torch.cuda.get_device_name(0), "gpu_memory_gb": None if REHEARSAL else round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1),
          "versions": {p: versions.version(p) for p in ("torch", "trl", "transformers", "peft", "accelerate", "datasets")}, "setup_seconds": round(time.time() - START)}
print(report, flush=True)


def save_report():
    report["total_seconds"] = round(time.time() - START)
    (OUT / f"report_{MODE}.json").write_text(json.dumps(report, indent=1))


def rows(name):
    return [json.loads(line) for line in (DATA / name).read_text("utf-8").splitlines()]


def base_model():
    # T4 cards have no bf16, so the frozen weights are fp16 and the LoRA weights stay in fp32.
    return AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.float32 if REHEARSAL else torch.float16, attn_implementation="sdpa").to(DEVICE)


tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
tokenizer.chat_template = get_training_chat_template(tokenizer)  # the same text form in training and in scoring
SCHEMAS = [get_json_schema(getattr(LeakCase(), tool.__name__)) for tool in TOOLS]


def settle(reset=False):
    if not REHEARSAL:
        torch.cuda.reset_peak_memory_stats() if reset else torch.cuda.synchronize()


class Watch(TrainerCallback):
    """Seconds, memory and loss of every step."""

    def __init__(self):
        self.steps, self.logs = [], []

    def on_step_begin(self, *_, **__):
        settle()
        self.at = time.time()

    def on_step_end(self, *_, **__):
        settle()
        self.steps.append(round(time.time() - self.at, 2))

    def on_log(self, args, state, control, logs=None, **_):
        self.logs.append({k: v for k, v in (logs or {}).items() if isinstance(v, (int, float))})


def finite(model):
    return all(bool(torch.isfinite(p).all()) for p in model.parameters() if p.requires_grad)


@torch.no_grad()
def score(model, cases, batch=10, longest=400):
    """Greedy investigations, several at a time. Returns every word the model wrote."""
    model.eval()
    model.config.use_cache = True
    done, start, written = [], time.time(), 0
    for at in range(0, len(cases), batch):
        group = []
        for case in cases[at : at + batch]:
            env = LeakCase()
            env.reset(json.dumps(case))
            group.append({"case": case, "env": env, "messages": prompt_of(case), "said": [], "open": True})
        for _ in range(2 * max(c["limit"] for c in cases[at : at + batch])):
            live = [g for g in group if g["open"]]
            if not live:
                break
            texts = [tokenizer.apply_chat_template(g["messages"], tools=SCHEMAS, add_generation_prompt=True, enable_thinking=False, tokenize=False) for g in live]
            inputs = tokenizer(texts, return_tensors="pt", padding=True, padding_side="left", add_special_tokens=False).to(DEVICE)
            output = model.generate(**inputs, max_new_tokens=longest, do_sample=False, temperature=None, top_p=None, top_k=None, pad_token_id=tokenizer.pad_token_id)[:, inputs["input_ids"].shape[1] :]
            for g, ids in zip(live, output):
                written += int((ids != tokenizer.pad_token_id).sum())
                text = tokenizer.decode(ids, skip_special_tokens=True).strip()
                g["said"].append(text)
                calls = []
                for block in re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", text, re.S):
                    try:
                        call = json.loads(block)
                        calls.append((call["name"], dict(call["arguments"])))
                    except (ValueError, KeyError, TypeError):
                        calls.append((None, {}))
                g["messages"].append({"role": "assistant", "content": text.split("<tool_call>")[0].strip(), "tool_calls": [{"type": "function", "function": {"name": n, "arguments": a}} for n, a in calls if n]})
                for name, arguments in calls:
                    try:
                        if name not in {t.__name__ for t in TOOLS}:
                            raise ValueError("no such tool")
                        answer = getattr(g["env"], name)(**arguments)
                    except (TypeError, ValueError) as error:
                        answer = f"Malformed call: {error}"
                    g["messages"].append({"role": "tool", "name": str(name), "content": answer})
                g["open"] = bool(calls) and g["env"]._submitted is None
        for g in group:
            done.append({"id": g["case"]["id"], "kind": g["case"]["kind"], "submitted": g["env"]._submitted, "questions": g["env"]._questions,
                         "score": case_score(g["case"]["answer"], g["env"]._submitted), "said": g["said"]})
    took = time.time() - start
    average = lambda kind: round(sum(d["score"] for d in done if d["kind"] == kind) / max(1, sum(d["kind"] == kind for d in done)), 4)
    return done, {"cases": len(done), "seconds": round(took), "seconds_per_case": round(took / len(done), 1), "tokens_written": written, "score_original": average("original"), "score_plain": average("plain"),
                  "no_answer": sum(d["submitted"] is None for d in done), "sha256": hashlib.sha256(json.dumps(done, ensure_ascii=False).encode()).hexdigest()}


def score_and_save(model, name, cases):
    done, short = score(model, cases)
    (OUT / f"answers_{name}_{MODE}.json").write_text(json.dumps(done, ensure_ascii=False, indent=1))
    report[f"score_{name}"] = short
    print(name, short, flush=True)
    save_report()


def train():
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer, SFTConfig, SFTTrainer

    set_seed(SEED)
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"], task_type="CAUSAL_LM")
    model = get_peft_model(base_model(), lora)
    common = dict(fp16=not REHEARSAL, bf16=False, use_cpu=bool(REHEARSAL), logging_steps=1, report_to="none", save_strategy="no", gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False}, seed=SEED)

    # 1. worked examples
    worked = rows("worked.jsonl")
    data = Dataset.from_list([tokenized(r["messages"]) for r in worked])
    watch = Watch()
    trainer = SFTTrainer(model=model, processing_class=tokenizer, train_dataset=data, callbacks=[watch],
                         args=SFTConfig(output_dir="/tmp/sft", max_steps=SFT_STEPS, per_device_train_batch_size=SFT_BATCH, learning_rate=2e-4, max_length=3584, dataset_kwargs={"skip_prepare_dataset": True}, **common))
    settle(reset=True)
    trainer.train()
    losses = [entry["loss"] for entry in watch.logs if "loss" in entry]
    steady = sorted(watch.steps[2:])
    report["worked_examples"] = {"steps": len(watch.steps), "batch": SFT_BATCH, "seconds_per_step": round(sum(steady) / len(steady), 2), "examples_per_minute": round(60 * SFT_BATCH * len(steady) / sum(steady), 1),
                                 "peak_memory_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2), "losses": [round(x, 4) for x in losses], "all_weights_finite": finite(model)}
    print(report["worked_examples"], flush=True)
    model.save_pretrained(OUT / "adapter_sft")
    save_report()
    dev = rows("dev.jsonl")
    score_and_save(model, "sft", dev)

    # 2. reinforcement learning, starting from those weights
    del trainer
    gc.collect()
    torch.cuda.empty_cache()
    model.config.use_cache = False
    play = Dataset.from_list([{"prompt": prompt_of(c), "packed": json.dumps(c, ensure_ascii=False)} for c in rows("play.jsonl")])
    watch = Watch()
    trainer = GRPOTrainer(model=model, processing_class=tokenizer, train_dataset=play, reward_funcs=reward, environment_factory=LeakCase, callbacks=[watch],
                          args=GRPOConfig(output_dir="/tmp/grpo", max_steps=RL_STEPS, per_device_train_batch_size=RL_CASES * RL_TRIES, num_generations=RL_TRIES, learning_rate=1e-5, max_completion_length=3072,
                                          max_tool_calling_iterations=26, chat_template_kwargs={"enable_thinking": False}, temperature=1.0, **common))
    settle(reset=True)
    trainer.train()
    keep = ("loss", "reward", "rewards/reward/mean", "completions/mean_length", "tools/call_frequency", "tools/failure_frequency", "entropy", "kl", "grad_norm")
    report["reinforcement"] = {"steps": len(watch.steps), "cases_per_step": RL_CASES, "tries_per_case": RL_TRIES, "seconds_of_each_step": watch.steps, "peak_memory_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                               "logs": [{k: round(v, 4) for k, v in entry.items() if k in keep} for entry in watch.logs if "loss" in entry], "all_weights_finite": finite(model)}
    print(report["reinforcement"], flush=True)
    model.save_pretrained(OUT / "adapter_grpo")
    save_report()
    score_and_save(model, "grpo", dev)


def tokenized(messages):
    """Token ids and labels. Only the agent's own turns count towards the loss."""
    out = tokenizer.apply_chat_template(messages, tools=SCHEMAS, return_dict=True, return_assistant_tokens_mask=True)
    labels = [i if m else -100 for i, m in zip(out["input_ids"], out["assistant_masks"])]
    assert 0 < sum(m for m in out["assistant_masks"]) < len(labels)
    return {"input_ids": out["input_ids"], "labels": labels}


def reload():
    dev = rows("dev.jsonl")
    for name in ("sft", "grpo"):
        folder = next(IN.rglob(f"adapter_{name}"))
        model = PeftModel.from_pretrained(base_model(), folder)
        score_and_save(model, name, dev)
        del model
        gc.collect()
        torch.cuda.empty_cache()


set_seed(SEED)
torch.use_deterministic_algorithms(True, warn_only=True)
train() if MODE == "train" else reload()
save_report()
print(json.dumps(report, indent=1))
