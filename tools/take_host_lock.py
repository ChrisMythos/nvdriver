#!/usr/bin/env python3
"""Take the lock LOCK of this host as root, for a tool that is not root: take_host_lock.py [--probe] LOCK

host_lock() of dual_gpu_parity.py starts it through sudo with a socket as stdin. The open lock file goes back through
that socket, so the tool has the lock itself: it stays until the tool and each child that keeps the file are over.

--probe is for a tool that has LOCK already, dev_reload.sh. Exit status 2: a command that outlived its run is still there.
"""
from pathlib import Path
import socket
import sys

import gpu_binding


def main():
    gpu_binding.HOST_LOCK = Path(sys.argv[-1])
    try:
        if "--probe" in sys.argv:
            gpu_binding.refuse_child()
        else:
            lock = gpu_binding.lock_host()
            with socket.socket(fileno=0) as tool:
                socket.send_fds(tool, [b"locked"], [lock])
    except BlockingIOError:
        return 2
    except OSError as error:
        raise SystemExit(f"cannot take or check {gpu_binding.HOST_LOCK}: {error}") from error
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
