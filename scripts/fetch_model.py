"""Download a larger model at its pinned revision and check its SHA-256.

    python scripts/fetch_model.py 4b

A stopped download goes on where it left off. It stops at 20% battery, and before free disk
falls below 5 GiB. Exit code 3 means it stopped early and can be started again.
"""

import hashlib
import http.client
import os
import sys
import time
import urllib.request

from run_llm import FOLDER, KEEP_FREE, MODELS, free
from leakagent.power import STOP_AT, battery

BLOCK = 2**20
SAFE = 32 * 2**20  # written to disk for certain every 32 MiB; at most this much is fetched twice


def pause():
    unplugged, percent = battery()
    if unplugged and percent <= STOP_AT:
        print(f"paused: battery at {percent}%. Plug in and run this again")
        sys.exit(3)
    if free() < KEEP_FREE + SAFE:
        print("stopped: free disk is close to 5 GiB")
        sys.exit(3)


def fetch(model):
    m = MODELS[model]
    part, final = FOLDER / (m["file"] + ".part"), FOLDER / m["file"]
    if final.exists():
        return print(f"{final.name} is already here")
    url = f"https://huggingface.co/{m['model']}/resolve/{m['revision']}/{m['file']}"
    with open(part, "r+b" if part.exists() else "w+b") as f:
        # The end of a file can be damaged when a laptop loses power, so fetch it again.
        at, size, failed = max(0, f.seek(0, os.SEEK_END) - SAFE), None, 0
        while size is None or at < size:
            pause()
            f.seek(at)
            f.truncate()
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers={"Range": f"bytes={at}-"}), timeout=60) as r:
                    if r.status != 206:
                        sys.exit(f"the server did not continue the file: {r.status}")
                    size = int(r.headers["Content-Range"].split("/")[1])
                    if free() - (size - at) < KEEP_FREE:
                        sys.exit("not enough disk for the whole file")
                    print(f"{at / 1e6:.0f} of {size / 1e6:.0f} MB", flush=True)
                    synced = at
                    while block := r.read(BLOCK):
                        f.write(block)
                        at += len(block)
                        failed = 0
                        if at - synced >= SAFE:
                            f.flush()
                            os.fsync(f.fileno())
                            synced = at
                            pause()
            except (OSError, http.client.HTTPException) as error:  # a lost connection, for example after hibernation
                failed += 1
                print(f"connection lost at {at / 1e6:.0f} MB: {error!r}", flush=True)
                if failed > 20:
                    sys.exit(3)
                time.sleep(min(60, 5 * failed))
        f.flush()
        os.fsync(f.fileno())
    with open(part, "rb") as f:
        found = hashlib.file_digest(f, "sha256").hexdigest()
    if found != m["sha256"]:
        sys.exit(f"wrong checksum: {found}")
    part.rename(final)
    print(f"{final.name}: checksum matches, {free() / 2**30:.1f} GiB free")


if __name__ == "__main__":
    fetch(sys.argv[1])
