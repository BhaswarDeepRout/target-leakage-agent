"""Rivals 4 and 5 on the development cases, with a local llama.cpp server.

    python scripts/run_llm.py one-shot --cases 5
    python scripts/run_llm.py agent
    python scripts/run_llm.py agent --plain
    python scripts/run_llm.py agent --model 8b --cases 5

Each finished case is saved at once to LEAKDATA/llm/runs, so a stopped run goes on
where it left off. `--thinking` lets the model think before it answers. `--model` picks a
larger model, for reference only: its scores go to results/llm_larger.json. The time each
run took is added to LEAKDATA/llm/runs/timing.jsonl.
"""

import argparse
import json
import shutil
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from run_rivals import load, summary
from leakagent.cases import DATA
from leakagent.llm import Server, agent, one_shot

FOLDER = DATA.parent / "llm"
MODELS = {
    "1.7b": {"model": "Qwen/Qwen3-1.7B-GGUF", "revision": "90862c4b9d2787eaed51d12237eafdfe7c5f6077", "file": "Qwen3-1.7B-Q8_0.gguf",
             "sha256": "061b54daade076b5d3362dac252678d17da8c68f07560be70818cace6590cb1a"},
    "4b": {"model": "Qwen/Qwen3-4B-GGUF", "revision": "bc640142c66e1fdd12af0bd68f40445458f3869b", "file": "Qwen3-4B-Q4_K_M.gguf",
           "sha256": "7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5"},
    "8b": {"model": "Qwen/Qwen3-8B-GGUF", "revision": "7c41481f57cb95916b40956ab2f0b139b296d974", "file": "Qwen3-8B-Q4_K_M.gguf",
           "sha256": "d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785"},
}
RUNNER = {"llama.cpp": "b13721 (Vulkan)", "temperature": 0}
KEEP_FREE = 5 * 2**30  # bytes of disk that must stay free
PORT, SLOTS, CONTEXT = 8091, 4, 8192


def free():
    return shutil.disk_usage(FOLDER).free


def start(model):
    log = open(FOLDER / "server.log", "w")
    server = subprocess.Popen([str(FOLDER / "vulkan" / "llama-server.exe"), "-m", str(FOLDER / model), "-ngl", "99", "--port", str(PORT), "--host", "127.0.0.1",
                               "-c", str(CONTEXT * SLOTS), "-np", str(SLOTS), "--jinja"], stdout=log, stderr=log)
    for _ in range(120):
        try:
            if json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2)).get("status") == "ok":
                return server
        except OSError:
            time.sleep(1)
    server.kill()
    raise RuntimeError("the server did not start")


def main():
    options = argparse.ArgumentParser()
    options.add_argument("kind", choices=["one-shot", "agent"])
    options.add_argument("--cases", type=int, default=300)
    options.add_argument("--thinking", action="store_true")
    options.add_argument("--plain", action="store_true", help="the plain slice instead of the 300 original cases")
    options.add_argument("--model", choices=list(MODELS), default="1.7b")
    options.add_argument("--minutes", type=float, default=1e9, help="stop starting new cases after this long")
    o = options.parse_args()
    cases, _ = load("dev", 20, "plain-dev-v1") if o.plain else load("dev", 60, "dev-v1")
    order = np.random.default_rng(0).permutation(len(cases))[: o.cases]  # a prefix is a fair sample
    chosen = [cases[i] for i in order]
    name = o.kind + (" thinking" if o.thinking else "")
    larger = o.model != "1.7b"
    path = FOLDER / "runs" / (o.model if larger else "") / f"{'plain-' if o.plain else ''}{name.replace(' ', '-')}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    done = {r["id"]: r for r in map(json.loads, path.read_text("utf-8").splitlines())} if path.exists() else {}
    todo = [c for c in chosen if c.id not in done]
    process, begun = start(MODELS[o.model]["file"]), time.time()
    try:
        def work(case):
            if time.time() - begun > 60 * o.minutes or free() < KEEP_FREE:
                return None
            server, t = Server(f"http://127.0.0.1:{PORT}", o.thinking, 2500 if o.thinking else 300), time.time()
            try:
                result = (agent if o.kind == "agent" else one_shot)(case, server)
            except (ConnectionError, TimeoutError):  # the server was stopped, so the case is run again next time
                return None
            except OSError as error:  # for example, a conversation longer than the context
                result = {"submitted": None, "questions": 0, "error": repr(error)[:200]}
            return {"id": case.id, **result, "seconds": round(time.time() - t, 1), "tokens": server.tokens}

        with ThreadPoolExecutor(SLOTS) as pool, open(path, "a", encoding="utf-8", newline="\n") as f:
            for r in pool.map(work, todo):
                if r:
                    done[r["id"]] = r
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
                    f.flush()
    finally:
        process.terminate()
    took, new = time.time() - begun, sum(c.id in done for c in todo)
    ready = [c for c in chosen if c.id in done]
    r = summary(ready, {c.id: (done[c.id]["submitted"], done[c.id]["questions"]) for c in ready})
    if new:
        with open(FOLDER / "runs" / "timing.jsonl", "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps({"model": o.model, "setting": name, "plain": o.plain, "cases": new, "seconds": round(took, 1), "at_once": SLOTS, "disk_free_gb": round(free() / 2**30, 2)}) + "\n")
        print(f"{new} cases in {took:.0f} s, {took / new:.1f} s each; 300 cases would take {300 * took / new / 60:.0f} minutes")
    print(f"{name}: {len(ready)} cases, score {r['score']:.3f}, flip {r['flip']['score']}, questions {r['questions']:.1f}, no answer {sum(done[c.id]['submitted'] is None for c in ready)}, "
          f"errors {sum('error' in done[c.id] for c in ready)}, answer tokens {np.mean([done[c.id].get('tokens', {}).get('answer', 0) for c in ready]):.0f}")
    if len(ready) >= 40:
        out = Path("results/llm_larger.json" if larger else "results/llm_plain.json" if o.plain else "results/llm_dev.json")
        saved = json.loads(out.read_text("utf-8")) if out.exists() else {}
        part = saved.setdefault(o.model, {}).setdefault("plain" if o.plain else "original", {}) if larger else saved
        part[name] = {**r, "versions": {**MODELS[o.model], **RUNNER}, "sample": len(ready) < len(cases), "malformed_calls": float(np.mean([done[c.id].get("malformed", 0) for c in ready])),
                       "no_answer": sum(done[c.id]["submitted"] is None for c in ready),
                       "server_errors": sum("error" in done[c.id] for c in ready), "answer_token_limit": 2500 if o.thinking else 300}
        out.write_text(json.dumps(saved, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).parent))
    main()
