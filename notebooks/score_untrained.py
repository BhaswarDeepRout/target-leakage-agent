"""Untrained Qwen3 models with thinking on the development cases. Runs as a private Kaggle script.

MODE "pilot": build llama.cpp, then run the same 9 cases on both cards.
MODE "all": reuse that build and run every case once, shared between the two cards.

One server per card, one slot, prompt caching off, one case at a time. Every finished case is
saved at once. Results of an earlier session, given as input, are kept and not run again.
"""

import hashlib
import json
import os
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

START = time.time()
MODE, STOP_AFTER = "pilot", 2.0  # hours: no new case starts within 10 minutes of this
COMMIT, BUILD = "9835ebd03ce75497e8c6ab04397d1ef4a5c47ebe", 13721
LIMIT, CONTEXT = 6480, 8192
MODELS = {
    "8b": ("Qwen/Qwen3-8B-GGUF", "7c41481f57cb95916b40956ab2f0b139b296d974", "Qwen3-8B-Q4_K_M.gguf", "d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785"),
    "4b": ("Qwen/Qwen3-4B-GGUF", "bc640142c66e1fdd12af0bd68f40445458f3869b", "Qwen3-4B-Q4_K_M.gguf", "7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5"),
    "1.7b": ("Qwen/Qwen3-1.7B-GGUF", "90862c4b9d2787eaed51d12237eafdfe7c5f6077", "Qwen3-1.7B-Q8_0.gguf", "061b54daade076b5d3362dac252678d17da8c68f07560be70818cace6590cb1a"),
}
IN, OUT, TMP, CARDS = Path("/kaggle/input"), Path("/kaggle/working"), Path("/tmp/score"), 2
REHEARSAL = os.environ.get("TLA_REHEARSAL")  # a folder with bin/ and models/: find bugs on a laptop, without GPU time
if REHEARSAL:
    IN, OUT, TMP = Path(REHEARSAL) / "in", Path(REHEARSAL) / "out", Path(REHEARSAL)
    MODE, LIMIT, MODELS = os.environ["TLA_MODE"], 60, {"1.7b": MODELS["1.7b"]}
OUT.mkdir(exist_ok=True)
(TMP / "models").mkdir(parents=True, exist_ok=True)
report = {"mode": MODE, "commit": COMMIT, "limit": LIMIT, "context": CONTEXT, "servers": [], "problems": []}
lock = threading.Lock()


def say(*words):
    print(f"[{(time.time() - START) / 60:6.1f} min]", *words, flush=True)


def save_report(**more):
    with lock:
        report.update(more, session_seconds=round(time.time() - START))
        (OUT / f"report_{MODE}.json").write_text(json.dumps(report, indent=1))


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def run(command, log):
    with open(TMP / log, "a") as f:
        if subprocess.run(command, stdout=f, stderr=subprocess.STDOUT).returncode:
            f.flush()
            raise RuntimeError(f"{command[:4]} failed:\n" + "\n".join((TMP / log).read_text(errors="replace").splitlines()[-40:]))


def fetch(model):
    repo, revision, name, checksum = MODELS[model]
    path = TMP / "models" / name
    if not path.exists():
        run(["curl", "-sSfL", "--retry", "5", "-o", str(path), f"https://huggingface.co/{repo}/resolve/{revision}/{name}"], f"fetch-{model}.log")
    assert sha(path) == checksum, f"{name} is not the pinned file"
    say(name, "has the pinned checksum")


def driver_library():
    """The NVIDIA driver library. Kaggle keeps it where CMake does not look."""
    places = ["/usr/local/nvidia/lib64", "/usr/lib64-nvidia", "/usr/lib/x86_64-linux-gnu", "/usr/local/cuda/lib64/stubs", "/usr/local/cuda/targets/x86_64-linux/lib/stubs"]
    found = [str(f) for place in places for f in sorted(Path(place).glob("libcuda.so*"))]
    listed = [line.split("=> ")[1] for line in subprocess.run(["ldconfig", "-p"], capture_output=True, text=True).stdout.splitlines() if "libcuda.so" in line]
    say("driver library:", found + listed)
    return (found + listed)[0]


def binary():
    """The server: from an earlier session if there is one, else built now."""
    if REHEARSAL:
        return next((TMP / "bin").glob("llama-server.exe"))
    target = OUT / "llama-server"
    if old := sorted(IN.rglob("llama-server")):
        shutil.copy(old[0], TMP / "llama-server")
        target = TMP / "llama-server"
    else:
        source, build = TMP / "llama.cpp", TMP / "build"
        run(["git", "clone", "-q", "--depth", "1", "--branch", f"b{BUILD}", "https://github.com/ggml-org/llama.cpp", str(source)], "build.log")
        assert subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip() == COMMIT
        run(["cmake", "-S", str(source), "-B", str(build), "-DCMAKE_BUILD_TYPE=Release", "-DGGML_CUDA=ON", f"-DCUDA_cuda_driver_LIBRARY={driver_library()}", "-DCMAKE_CUDA_ARCHITECTURES=75", "-DGGML_NATIVE=OFF", "-DBUILD_SHARED_LIBS=OFF",
             "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF", "-DLLAMA_BUILD_APP=OFF", "-DLLAMA_USE_PREBUILT_UI=OFF", "-DLLAMA_OPENSSL=OFF", f"-DLLAMA_BUILD_NUMBER={BUILD}"], "build.log")
        run(["cmake", "--build", str(build), "--target", "llama-server", "-j", str(os.cpu_count())], "build.log")
        shutil.copy(build / "bin" / "llama-server", target)
    target.chmod(0o755)
    report["binary_sha256"] = sha(target)
    report["binary_version"] = subprocess.run([str(target), "--version"], capture_output=True, text=True).stderr.strip().splitlines()[-2:]
    say("server ready", report["binary_version"], report["binary_sha256"][:12])
    return target


def start(server, model, card):
    port, begun = 8091 + card, time.time()
    log = open(OUT / f"server-{MODE}-{card}-{model}.log", "a")
    process = subprocess.Popen([str(server), "-m", str(TMP / "models" / MODELS[model][2]), "-ngl", "99", "--port", str(port), "--host", "127.0.0.1", "-c", str(CONTEXT), "-np", "1", "--jinja",
                                "--no-cache-prompt", "--cache-ram", "0"], stdout=log, stderr=log, env={**os.environ, "CUDA_VISIBLE_DEVICES": str(card)})
    while time.time() - begun < 300 and process.poll() is None:
        try:
            if json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2)).get("status") == "ok":
                with lock:
                    report["servers"].append({"card": card, "model": model, "load_seconds": round(time.time() - begun, 1)})
                return process, port
        except OSError:
            time.sleep(1)
    process.kill()
    raise RuntimeError(f"the server did not start for {model} on card {card}")


def ask(port, messages):
    """The same request as `Server.chat` in src/leakagent/llm.py, with caching off."""
    body = {"messages": messages, "temperature": 0, "seed": 0, "max_tokens": LIMIT, "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": True}}
    request = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    begun = time.time()
    with urllib.request.urlopen(request, timeout=3600) as r:
        reply = json.load(r)
    message = reply["choices"][0]["message"]
    return {"text": message.get("content") or "", "thinking": message.get("reasoning_content") or "", "finish": reply["choices"][0]["finish_reason"], "seconds": round(time.time() - begun, 2),
            "tokens": {"prompt": reply["usage"]["prompt_tokens"], "answer": reply["usage"]["completion_tokens"]}, "timings": reply.get("timings")}


def work(card, server, take):
    """Run cases on one card until `take` has none left. A new model gets a fresh server."""
    process = now = None
    failures = 0
    try:
        with open(OUT / f"{MODE}-card{card}.jsonl", "a", encoding="utf-8", newline="\n") as f:
            while time.time() - START < STOP_AFTER * 3600 - 600 and (case := take(card, now)):
                if case["model"] != now or process.poll() is not None:
                    if process:
                        process.kill()
                        process.wait()
                    process, port = start(server, case["model"], card)
                    now = case["model"]
                try:
                    result = ask(port, case["messages"])
                except (OSError, KeyError, ValueError) as error:  # not saved, so the next session runs it again
                    detail = error.read().decode(errors="replace")[:300] if isinstance(error, urllib.error.HTTPError) else ""
                    failures += 1
                    with lock:
                        report["problems"].append({"card": card, "model": case["model"], "id": case["id"], "error": repr(error)[:200], "detail": detail})
                    say("PROBLEM", card, case["id"], repr(error)[:200], detail)
                    if failures >= 5:
                        break
                    continue
                f.write(json.dumps({"model": case["model"], "id": case["id"], "card": card, **result}, ensure_ascii=False) + "\n")
                f.flush()
                os.fsync(f.fileno())
                say(f"card {card}", case["model"], case["id"], result["tokens"]["answer"], "tokens", result["seconds"], "s", result["finish"])
                save_report()
    except Exception as error:
        with lock:
            report["problems"].append({"card": card, "error": repr(error)[:500]})
        say("CARD STOPPED", card, repr(error)[:500])
    finally:
        if process:
            process.kill()
            process.wait()


def main():
    cases = [json.loads(line) for line in next(IN.rglob("cases.jsonl")).read_text("utf-8").splitlines()]
    cases = [c for c in cases if c["model"] in MODELS and (c["pilot"] or MODE == "all")]
    if REHEARSAL:
        cases = cases[:6]
    if not REHEARSAL:
        cards = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,uuid", "--format=csv,noheader"], text=True).strip().splitlines()
        report["cards"] = [c.rsplit(",", 1)[0] for c in cards]
        report["cuda"] = subprocess.run(["nvcc", "--version"], capture_output=True, text=True).stdout.strip().splitlines()[-2:]
        say(report["cards"], report["cuda"])
        assert len(cards) == CARDS and all("T4" in c for c in cards), cards
    fetching = [threading.Thread(target=fetch, args=(m,)) for m in MODELS]
    for t in fetching:
        t.start()
    server = binary()
    for t in fetching:
        t.join()
    for m in MODELS:
        assert sha(TMP / "models" / MODELS[m][2]) == MODELS[m][3]
    save_report(setup_seconds=round(time.time() - START))

    order = list(MODELS)
    cases.sort(key=lambda c: order.index(c["model"]))  # the slowest model first
    if MODE == "pilot":
        queues = {card: list(cases) for card in range(CARDS)}
        take = lambda card, now: queues[card].pop(0) if queues[card] else None
    else:
        done = {(r["model"], r["id"]) for p in IN.rglob("all-card*.jsonl") for r in map(json.loads, p.read_text("utf-8").splitlines())}
        left = [c for c in cases if (c["model"], c["id"]) not in done]
        say(len(done), "cases from earlier sessions,", len(left), "to run")

        def take(card, now):
            with lock:
                return left.pop(0) if left else None
    threads = [threading.Thread(target=work, args=(card, server, take)) for card in range(CARDS)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    saved = sum(len(p.read_text("utf-8").splitlines()) for p in OUT.glob(f"{MODE}-card*.jsonl"))
    save_report(cases_saved=saved, cases_wanted=len(cases) * (CARDS if MODE == "pilot" else 1))
    say("finished", saved, "saved,", len(report["problems"]), "problems")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        report["problems"].append({"error": repr(error)[:3000]})
        save_report()
        raise
