"""Rivals 4 and 5 on the development cases, with a local llama.cpp server.

    python scripts/run_llm.py one-shot --cases 5
    python scripts/run_llm.py agent
    python scripts/run_llm.py agent --plain
    python scripts/run_llm.py agent --model 8b --cases 5
    python scripts/run_llm.py all-evidence --thinking --model 8b --cases 40

Each finished case is saved at once to LEAKDATA/llm/runs, so a stopped run goes on
where it left off. `--thinking` lets the model think before it answers. `--model` picks a
larger model, for reference only: its scores go to results/llm_larger.json. The time each
run took is added to LEAKDATA/llm/runs/timing.jsonl.

No new case starts at 25% battery or below, and everything stops at 20% with exit code 3,
also when plugged in. Run the same command again to go on. If the laptop slept or hibernated, the cases
that were running are run again with a fresh server.
"""

import argparse
import http.client
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from run_rivals import load, summary
from leakagent.cases import DATA
from leakagent.llm import Server, agent, all_evidence_prompt, one_shot
from leakagent.power import Guard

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


def start(model, slots=SLOTS, cache=True):
    log = open(FOLDER / "server.log", "w")
    server = subprocess.Popen([str(FOLDER / "vulkan" / "llama-server.exe"), "-m", str(FOLDER / model), "-ngl", "99", "--port", str(PORT), "--host", "127.0.0.1",
                               "-c", str(CONTEXT * slots), "-np", str(slots), "--jinja", *([] if cache else ["--no-cache-prompt", "--cache-ram", "0"])], stdout=log, stderr=log)
    for _ in range(120):
        try:
            if json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2)).get("status") == "ok":
                return server
        except OSError:
            time.sleep(1)
    server.kill()
    raise RuntimeError("the server did not start")


def read_runs(path):
    """The finished cases. A last line that was cut off, for example by a power loss, is dropped."""
    if not path.exists():
        return {}
    raw = path.read_bytes()
    whole = raw[: raw.rfind(b"\n") + 1]
    if whole != raw:
        path.write_bytes(whole)
    return {r["id"]: r for r in map(json.loads, whole.decode("utf-8").splitlines())}


def run_cases(todo, play, launch, path, may_go_on=lambda: True, new_guard=Guard, at_once=SLOTS):
    """Play the cases and save each one to disk as soon as it is finished.

    `play(case)` returns a result, `launch()` starts the server. Returns the finished cases
    and whether the laptop slept, ran out of battery or was unplugged on the way."""
    done, info = {}, {"slept": 0, "paused": False, "power": set()}
    while True:
        left = [c for c in todo if c.id not in done]
        first = new_guard()
        if not left or not first.may_start():
            info["paused"] |= bool(left)
            info["power"] |= first.power
            break
        process = launch()
        with new_guard(on_stop=process.kill) as guard:
            def work(case):
                if not guard.may_start() or not may_go_on():
                    return None
                try:
                    result = play(case)
                except urllib.error.HTTPError as error:  # the server answered with an error, for example a conversation longer than the context
                    result = {"submitted": None, "questions": 0, "error": repr(error)[:200]}
                except (OSError, http.client.HTTPException):  # the server is gone, so the case is run again next time
                    return None
                return {"id": case.id, **result} if guard.check() else None

            try:
                with ThreadPoolExecutor(at_once) as pool, open(path, "a", encoding="utf-8", newline="\n") as f:
                    for finished in as_completed([pool.submit(work, c) for c in left]):
                        if r := finished.result():
                            done[r["id"]] = r
                            f.write(json.dumps(r, ensure_ascii=False) + "\n")
                            f.flush()
                            os.fsync(f.fileno())
            finally:
                process.terminate()
                process.wait()
        info["power"] |= guard.power
        info["slept"] += guard.slept
        if not (guard.slept or guard.was_low):
            break
        if guard.slept:
            print("the laptop slept: running the interrupted cases again", flush=True)
    return done, info


def main():
    options = argparse.ArgumentParser()
    options.add_argument("kind", choices=["one-shot", "agent", "all-evidence"])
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
    done = read_runs(path)
    todo = [c for c in chosen if c.id not in done]
    begun = time.time()

    def play(case):
        server, t = Server(f"http://127.0.0.1:{PORT}", o.thinking, 2500 if o.thinking else 300), time.time()
        result = agent(case, server) if o.kind == "agent" else one_shot(case, server, all_evidence_prompt) if o.kind == "all-evidence" else one_shot(case, server)
        return {**result, "seconds": round(time.time() - t, 1), "tokens": server.tokens}

    found, info = run_cases(todo, play, lambda: start(MODELS[o.model]["file"]), path, lambda: time.time() - begun <= 60 * o.minutes and free() >= KEEP_FREE)
    done |= found
    took, new = time.time() - begun, sum(c.id in done for c in todo)
    ready = [c for c in chosen if c.id in done]
    if not ready:
        print("no case finished")
        sys.exit(3 if info["paused"] else 1)
    r = summary(ready, {c.id: (done[c.id]["submitted"], done[c.id]["questions"]) for c in ready})
    if new:
        with open(FOLDER / "runs" / "timing.jsonl", "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps({"model": o.model, "setting": name, "plain": o.plain, "cases": new, "seconds": round(took, 1), "at_once": SLOTS, "power": sorted(info["power"]), "slept": info["slept"], "paused": info["paused"], "disk_free_gb": round(free() / 2**30, 2)}) + "\n")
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
    if info["paused"]:
        print(f"paused for the battery with {len(ready)} of {len(chosen)} cases saved. Charge above 25% and run the same command again")
        sys.exit(3)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).parent))
    main()
