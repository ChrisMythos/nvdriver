#!/usr/bin/env python3
"""Take the lock LOCK of this host as root, for a tool that is not root: take_host_lock.py [--probe] LOCK

host_lock() of dual_gpu_parity.py starts it through sudo with a socket as stdin. The open lock file goes back through
that socket, so the tool has the lock itself: it stays until the tool and each child that keeps the file are over.

--probe is for a tool that has locked LOCK already, dev_reload.sh: is that file as it has to be, and is no command there
that outlived its run? Exit status 2: there is one.
"""
import errno
import fcntl
import os
from pathlib import Path
import socket
import sys

import gpu_binding


def probe():
    lock = gpu_binding.open_lock(gpu_binding.HOST_LOCK, create=False)
    if lock is None:
        raise OSError(errno.ENOENT, "it is missing")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        raise OSError(errno.ENOLCK, "the caller has not locked it")
    except BlockingIOError:  # so this is the file that the caller has locked
        pass
    finally:
        os.close(lock)
    gpu_binding.refuse_child()


def hand_over():
    lock = gpu_binding.lock_host()
    with socket.socket(fileno=0) as tool:
        if socket.send_fds(tool, [gpu_binding.LOCK_MARKER], [lock]) != len(gpu_binding.LOCK_MARKER):
            raise OSError(errno.EIO, "it could not be passed on")


def main():
    gpu_binding.HOST_LOCK = Path(sys.argv[-1])
    try:
        (probe if "--probe" in sys.argv else hand_over)()
    except BlockingIOError:
        return 2
    except OSError as error:
        raise SystemExit(f"cannot take or check {gpu_binding.HOST_LOCK}: {error}") from error
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
