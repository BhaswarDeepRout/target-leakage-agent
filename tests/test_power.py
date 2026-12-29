"""Long laptop runs stop at 20% battery and lose no finished case, also after hibernation."""

import io
import json
import sys
import threading
import urllib.error
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
from run_llm import read_runs, run_cases  # noqa: E402

from leakagent.power import Guard, battery  # noqa: E402


class Laptop:
    """A pretend battery and clock."""

    def __init__(self, unplugged=False, percent=90):
        self.unplugged, self.percent, self.now, self.servers = unplugged, percent, 0, []

    def guard(self, on_stop=lambda: None):
        return Guard(on_stop, lambda: (self.unplugged, self.percent), lambda: self.now, every=0.01)

    def launch(self):
        server = SimpleNamespace(alive=True)
        server.kill = server.terminate = lambda: setattr(server, "alive", False)
        server.wait = lambda: None
        self.servers.append(server)
        return server

    def run(self, play, path, count=12):
        return run_cases([SimpleNamespace(id=str(i)) for i in range(count)], play, self.launch, path, new_guard=self.guard)


def answer(case):
    return {"submitted": [], "questions": 0}


def test_windows_reports_the_battery():
    unplugged, percent = battery()
    assert isinstance(unplugged, bool) and 0 <= percent <= 100


@pytest.mark.parametrize("unplugged, percent, starts, goes_on", [(True, 26, True, True), (True, 25, False, True), (True, 21, False, True), (True, 20, False, False), (False, 26, True, True), (False, 25, False, True), (False, 20, False, False)])
def test_limits(unplugged, percent, starts, goes_on):
    guard = Laptop(unplugged, percent).guard()
    assert (guard.may_start(), guard.check()) == (starts, goes_on)


def test_everything_is_saved_on_mains(tmp_path):
    done, info = Laptop().run(answer, tmp_path / "a.jsonl")
    assert len(done) == 12 and set(read_runs(tmp_path / "a.jsonl")) == set(done)
    assert not info["paused"] and not info["slept"] and info["power"] == {"mains"}


def test_at_20_percent_the_server_stops_and_the_rest_runs_later(tmp_path):
    laptop, path = Laptop(True, 60), tmp_path / "a.jsonl"

    def play(case):
        if case.id == "5":
            laptop.percent = 20
            while laptop.servers[-1].alive:  # a reply that never comes, until the guard stops the server
                threading.Event().wait(0.01)
            raise ConnectionResetError
        return answer(case)

    done, info = laptop.run(play, path)
    assert info["paused"] and not laptop.servers[-1].alive and "5" not in done
    assert set(read_runs(path)) == set(done)
    assert all("error" not in r for r in done.values())


def test_a_weak_charger_does_not_switch_the_limit_off(tmp_path):
    laptop = Laptop(False, 60)

    def play(case):
        laptop.percent -= 10
        return answer(case)

    done, info = laptop.run(play, tmp_path / "a.jsonl")
    assert info["paused"] and 0 < len(done) < 12 and info["power"] == {"mains"}


def test_nothing_starts_on_a_low_battery(tmp_path):
    laptop = Laptop(True, 22)
    done, info = laptop.run(answer, tmp_path / "a.jsonl")
    assert not done and info["paused"] and not laptop.servers


def test_after_hibernation_running_cases_are_run_again(tmp_path):
    laptop, tries = Laptop(), []

    def play(case):
        tries.append(case.id)
        if case.id == "5" and tries.count("5") == 1:
            laptop.now += 3600
            raise urllib.error.HTTPError("", 500, "the graphics chip lost the model", {}, io.BytesIO())
        return answer(case)

    done, info = laptop.run(play, tmp_path / "a.jsonl")
    assert len(done) == 12 and info["slept"] == 1 and len(laptop.servers) == 2 and tries.count("5") == 2
    assert all("error" not in r for r in done.values())


def test_an_error_from_a_live_server_still_counts(tmp_path):
    def play(case):
        raise urllib.error.HTTPError("", 500, "conversation too long", {}, io.BytesIO())

    done, _ = Laptop().run(play, tmp_path / "a.jsonl", count=2)
    assert len(done) == 2 and all(r["submitted"] is None and "error" in r for r in done.values())


def test_a_line_cut_off_by_a_power_loss_is_dropped(tmp_path):
    path = tmp_path / "a.jsonl"
    path.write_text(json.dumps({"id": "0"}) + '\n{"id": "1", "subm', encoding="utf-8", newline="\n")
    assert set(read_runs(path)) == {"0"}
    assert path.read_text("utf-8").endswith("}\n")


def test_charging_during_the_wind_down_goes_on_with_the_rest(tmp_path):
    laptop, skipped = Laptop(True, 60), threading.Event()

    def play(case):
        if case.id == "0":
            laptop.percent = 24
            skipped.wait(0.3)  # the others are turned away meanwhile
            laptop.unplugged, laptop.percent = False, 40
        return answer(case)

    done, info = laptop.run(play, tmp_path / "a.jsonl")
    assert len(done) == 12 and not info["paused"] and info["power"] == {"battery", "mains"}
