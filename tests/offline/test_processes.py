#!/usr/bin/env python3
"""Offline tests for the cleanup of processes.py: it ends the process of the test, and never another one."""
import errno
import os
import signal
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import processes


class EndByPidFileTests(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root = Path(td.name)
        self.path = self.root / "pid"

    def start(self, marker, **env):
        run = subprocess.Popen(["/bin/sleep", "100"], env={"TEST_ROOT": marker, **env})
        self.addCleanup(run.wait)
        self.addCleanup(run.kill)
        # Right after Popen() it can still have the environment of this process. One that writes its PID itself cannot.
        own = os.fsencode(f"TEST_ROOT={marker}\0")
        processes.wait_until(lambda: Path(f"/proc/{run.pid}/environ").read_bytes().startswith(own))
        self.path.write_text(f"{run.pid}\n")
        return run

    def test_process_of_the_test_ends_once(self):
        run = self.start(str(self.root), OTHER=os.fsdecode(b"\xff\xfe"))
        self.assertTrue(processes.end_by_pid_file(self.path, self.root))
        self.assertEqual(run.wait(10), -signal.SIGKILL)
        with mock.patch.object(os, "pidfd_open") as opened:
            self.assertFalse(processes.end_by_pid_file(self.path, self.root))
            opened.assert_not_called()

    def test_zombie_is_over(self):
        run = self.start(str(self.root))
        run.kill()
        processes.wait_unreaped(run, 10)
        self.assertFalse(processes.end_by_pid_file(self.path, self.root))
        self.assertEqual(run.wait(10), -signal.SIGKILL)

    def test_other_process_with_that_number_goes_on(self):
        for marker, env in ((f"{self.root}-other", {}), ("", {"PATH": f"{self.root}:/bin"}), ("", {"X": f"TEST_ROOT={self.root}"})):
            with self.subTest(marker=marker, env=env):
                run = self.start(marker, **env)
                self.assertFalse(processes.end_by_pid_file(self.path, self.root))
                self.assertIsNone(run.poll())

    def test_environment_is_empty_during_an_exec(self):
        run = self.start(str(self.root))
        real, seen = Path.read_bytes, []

        def read(path):
            seen.append(path)
            return b"" if len(seen) < 4 else real(path)
        with mock.patch.object(Path, "read_bytes", read):
            self.assertTrue(processes.end_by_pid_file(self.path, self.root))
        self.assertEqual(run.wait(10), -signal.SIGKILL)

    def test_process_without_an_environment_goes_on(self):
        run = self.start(str(self.root))
        with mock.patch.object(Path, "read_bytes", return_value=b""):
            self.assertFalse(processes.end_by_pid_file(self.path, self.root))
        self.assertIsNone(run.poll())

    def test_number_is_read_once(self):
        other, run = self.start("elsewhere"), self.start(str(self.root))
        path = mock.Mock()
        path.read_text.side_effect = [str(run.pid), str(other.pid)]
        self.assertTrue(processes.end_by_pid_file(path, self.root))
        self.assertEqual((run.wait(10), other.poll()), (-signal.SIGKILL, None))

    def test_what_is_not_known_is_an_error(self):
        run = self.start(str(self.root))
        before = os.listdir("/proc/self/fd")
        for name, target in (("pidfd_open", os), ("read_bytes", Path), ("pidfd_send_signal", signal)):
            with self.subTest(name=name), mock.patch.object(target, name, side_effect=PermissionError(errno.EPERM, "no")):
                self.assertRaises(PermissionError, processes.end_by_pid_file, self.path, self.root)
        self.assertEqual((run.poll(), self.path.exists(), os.listdir("/proc/self/fd")), (None, True, before))
        for text in ("0", "-1", "", "x"):
            with self.subTest(text=text):
                self.path.write_text(text)
                self.assertRaises(ValueError, processes.end_by_pid_file, self.path, self.root)

    def test_process_that_vanished_is_over(self):
        for name, target, error in (("pidfd_open", os, errno.ESRCH), ("pidfd_open", os, errno.EINVAL),
                                    ("read_bytes", Path, errno.ENOENT), ("read_bytes", Path, errno.ESRCH), ("pidfd_send_signal", signal, errno.ESRCH)):
            with self.subTest(name=name, error=error):
                self.start(str(self.root))
                with mock.patch.object(target, name, side_effect=OSError(error, os.strerror(error))):
                    self.assertFalse(processes.end_by_pid_file(self.path, self.root))
                self.assertFalse(self.path.exists())


if __name__ == "__main__":
    unittest.main()
