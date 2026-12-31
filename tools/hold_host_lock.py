#!/usr/bin/env python3
"""hold_host_lock.py LOCK: the root process of host_lock() in dual_gpu_parity.py, which starts it.

It says "locked" once it has LOCK, the lock of this host, and gives it back, by ending, only when its stdin is at the end
and no command that outlived gpu_binding.py is left (lock_child() there). As long as either is not certain, it stays.
"""
import signal

for stop in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
    signal.signal(stop, signal.SIG_IGN)  # they reach the whole process group, and the run still has to clean up

import fcntl  # noqa: E402
import os  # noqa: E402
from pathlib import Path  # noqa: E402
import sys  # noqa: E402
import syslog  # noqa: E402
import time  # noqa: E402

import gpu_binding  # noqa: E402


def insist(step):
    """Repeat `step` until it works. The run can be over by then, so the first failure goes to the system log."""
    told = False
    while True:
        try:
            return step()
        except (OSError, MemoryError) as error:
            if not told:
                told = True
                why = "a command of the last run is still there" if isinstance(error, BlockingIOError) else str(error)
                syslog.syslog(syslog.LOG_WARNING, f"{gpu_binding.HOST_LOCK} stays locked: {why}")
            time.sleep(0.5)


def read_to_end():
    while os.read(0, 4096):
        pass


def main():
    gpu_binding.HOST_LOCK = Path(sys.argv[1])
    gpu_binding.lock_host()
    # Open from here on, so that nothing but the lock itself can fail at the end.
    child = gpu_binding.lock_child(fcntl.LOCK_EX)
    fcntl.flock(child, fcntl.LOCK_UN)
    print("locked", flush=True)
    insist(read_to_end)
    insist(lambda: fcntl.flock(child, fcntl.LOCK_EX | fcntl.LOCK_NB))


if __name__ == "__main__":
    main()
