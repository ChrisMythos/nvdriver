"""Test archive publication with synthetic input files and archive writers."""

import gzip
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[2] / "tools/vm/build_initramfs.sh"


class ArchiveBuildTests(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name)
        self.script = self.root / "tools/vm/build_initramfs.sh"
        self.script.parent.mkdir(parents=True)
        shutil.copyfile(SCRIPT, self.script)

        # All inputs are regular files. Supplying a console fixture and an
        # explicit kernel image keeps privileged helpers out of this test.
        for name in ("busybox", "kernel", "target/vm/root/dev/console",
                     "target/vm-module/nv_rs_edu_test.ko", "target/vm-module/rmapi_user_test",
                     "target/vm-module/uvm_managed_test"):
            artifact = self.root / name
            artifact.parent.mkdir(parents=True, exist_ok=True)
            artifact.write_text("synthetic fixture\n", encoding="utf-8")

        self.output = self.root / "target/vm/initramfs.cpio.gz"
        self.bin_dir = self.root / "bin"
        self.bin_dir.mkdir()
        self.stub("sudo", 'echo "unexpected sudo invocation" >&2\nexit 99')

    def stub(self, name, body):
        command = self.bin_dir / name
        command.write_text("#!/bin/sh\n" + body + "\n", encoding="utf-8")
        command.chmod(0o755)

    def build(self):
        env = dict(os.environ, BUSYBOX=str(self.root / "busybox"),
                   NV_RS_VMLINUZ=str(self.root / "kernel"), PATH=f"{self.bin_dir}:/usr/bin:/bin")
        result = subprocess.run(["/bin/sh", str(self.script)], env=env,
                                capture_output=True, text=True, check=False)
        self.assertNotIn("unexpected sudo invocation", result.stderr)
        self.assertFalse(list(self.output.parent.glob(".initramfs.*")))
        return result

    def test_cpio_failure_does_not_replace_a_known_good_archive(self):
        self.output.write_bytes(b"previous archive")
        self.stub("cpio", 'cat >/dev/null\nprintf "partial archive"\nexit 1')
        result = self.build()
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.output.read_bytes(), b"previous archive")

    def test_find_failure_does_not_publish_an_archive(self):
        self.stub("find", "exit 1")
        self.stub("cpio", 'cat >/dev/null\nprintf "partial archive"')
        result = self.build()
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self.output.exists())

    def test_successful_writer_publishes_compressed_output(self):
        self.stub("cpio", 'cat >/dev/null\nprintf "synthetic archive"')
        result = self.build()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(gzip.decompress(self.output.read_bytes()), b"synthetic archive")


if __name__ == "__main__":
    unittest.main()
