#!/usr/bin/env python3
"""Run a command under the lock of this host: with_host_lock.py COMMAND [ARGUMENT...]

For a shell script that has to hold the lock of dual_gpu_parity.py and gpu_binding.py for its whole run. This process
becomes the command. The lock goes back when the command and each child that keeps its open files are over; sudo
closes them, so a command under sudo needs a shell around it. What outlives gpu_binding.py --lock-held keeps other
runs away too (child_lock() there). A busy lock is a refusal, nothing is run then. run_stage8b.sh and dev_reload.sh use it.
"""
import sys

from dual_gpu_parity import LOCK_BUSY, host_lock
from gpu_binding import become

if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    if host_lock() is None:  # else its open file stays open in the exec
        raise SystemExit(LOCK_BUSY)
    become(sys.argv[1:])
