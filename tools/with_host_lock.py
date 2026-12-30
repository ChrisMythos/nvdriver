#!/usr/bin/env python3
"""Run a command under the lock of this host: with_host_lock.py COMMAND [ARGUMENT...]

For a shell script that has to hold the lock of dual_gpu_parity.py and gpu_binding.py for its whole run. This process
becomes the command. The lock goes back when the command and each child that keeps its open files are over. The command
finds the descriptor that holds it in NV_RS_HOST_LOCK_FD. A busy lock is a refusal, nothing is run then.
"""
import os
import sys

from dual_gpu_parity import LOCK_BUSY, host_lock

if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    lock = host_lock()
    if lock.stdout.readline() != "locked\n":
        raise SystemExit(LOCK_BUSY)
    os.environ["NV_RS_HOST_LOCK_FD"] = str(lock.stdin.fileno())
    os.execvp(sys.argv[1], sys.argv[1:])
