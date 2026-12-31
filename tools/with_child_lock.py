#!/usr/bin/env python3
"""Run a command as root that keeps the second lock of this host: with_child_lock.py LOCK COMMAND [ARGUMENT...]

For a run that has the lock LOCK. This process becomes the command, so other runs stay away until that one is over, also
when nobody waits for it any more (child_lock() of gpu_binding.py). Without the lock the command does not run.
"""
import sys

import gpu_binding

if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    gpu_binding.HOST_LOCK = sys.argv[1]
    try:
        gpu_binding.lock_child()
    except OSError as error:
        raise SystemExit(f"cannot take {gpu_binding.child_lock()}: {error}") from error
    gpu_binding.become(sys.argv[2:])
