"""Stop long laptop work before the battery runs out, and notice when the laptop slept.

The limits hold on mains too: a weak charger can lose more than it gains while the graphics
chip works, so being plugged in does not mean that the battery is safe."""

import ctypes
import threading
import time

STOP_AT = 20  # percent of battery: stop now
WIND_DOWN_AT = 25  # percent of battery: start nothing new, so that running cases can finish


def battery():
    """(on battery power, percent left). Percent is 100 if Windows does not know it."""

    class Status(ctypes.Structure):
        _fields_ = [("ac", ctypes.c_ubyte), ("flag", ctypes.c_ubyte), ("percent", ctypes.c_ubyte), ("saver", ctypes.c_ubyte), ("left", ctypes.c_ulong), ("full", ctypes.c_ulong)]

    s = Status()
    if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(s)):
        raise OSError("Windows did not report the battery")
    return s.ac == 0, 100 if s.percent > 100 else s.percent


class Guard:
    """Checks every few seconds. `on_stop` runs once, when the work has to stop.

    A jump in the clock means the laptop slept or hibernated. Work that was running then is
    not trusted, because the graphics chip may have lost the model."""

    def __init__(self, on_stop=lambda: None, read=battery, clock=time.time, every=5, jump=30):
        self.on_stop, self.read, self.clock, self.every, self.jump = on_stop, read, clock, every, jump
        self.slept = self.low = self.was_low = self.empty = False
        self.power, self.last, self.lock, self.over = set(), clock(), threading.RLock(), threading.Event()

    def check(self):
        """True while the work may go on."""
        with self.lock:
            before, now = self.stopped, self.clock()
            self.slept |= now - self.last > self.jump
            self.last = now
            unplugged, self.percent = self.read()
            self.power.add("battery" if unplugged else "mains")
            self.low = self.percent <= WIND_DOWN_AT
            self.was_low |= self.low
            self.empty |= self.percent <= STOP_AT
            if self.stopped and not before:
                self.on_stop()
            return not self.stopped

    @property
    def stopped(self):
        return self.slept or self.empty

    def may_start(self):
        return self.check() and not self.low

    def __enter__(self):
        self.check()

        def watch():
            while not self.over.wait(self.every):
                self.check()

        threading.Thread(target=watch, daemon=True).start()
        return self

    def __exit__(self, *_):
        self.over.set()
