"""For tests that wait for processes which are not their own children. A zombie is over, too."""
import os
import time
from pathlib import Path


def wait_pid_file(path: Path, timeout: float = 5.0) -> int:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists():
            text = path.read_text(encoding="utf-8").strip()
            if text:
                return int(text)
        time.sleep(0.02)
    raise AssertionError(f"timed out waiting for PID file {path}")


def is_pid_running(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
    except (FileNotFoundError, ProcessLookupError):
        return False
    rparen = stat.rfind(")")
    if rparen != -1:
        fields = stat[rparen + 2 :].split()
        if fields and fields[0] in ("Z", "X", "x"):
            return False
    return True


def wait_pid_gone(pid: int, timeout: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not is_pid_running(pid):
            return True
        time.sleep(0.02)
    return not is_pid_running(pid)
