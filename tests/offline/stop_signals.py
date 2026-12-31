"""For tests that send signals to a process of their own.

stop_signals.py COMMAND [ARGUMENT...] becomes the command after by_default(), for a test that has threads: no Python code
may run between fork and exec there."""
import os
import signal
import sys


def by_default():
    """As preexec_fn: the process does not inherit that one of these is ignored, as from nohup or a background job."""
    for stop in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(stop, signal.SIG_DFL)


if __name__ == "__main__":
    by_default()
    for ignored in (signal.SIGPIPE, signal.SIGXFSZ):  # by Python
        signal.signal(ignored, signal.SIG_DFL)
    os.execvp(sys.argv[1], sys.argv[1:])
