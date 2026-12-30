"""tools/dma_retention.py: load and unload order, ownership, and whether the helper module holds a retained PCI claim."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

TOOL = Path(__file__).resolve().parents[2] / "tools/dma_retention.py"
with mock.patch.object(sys, "path", [str(TOOL.parent), *sys.path]):
    import dma_retention

CORE = Path("/build/nvidia_rs.ko")
HELPER = dma_retention.NAME


class DmaRetentionTests(unittest.TestCase):
    def test_claim_is_a_reference_beyond_the_modules_that_use_it(self):
        for refcnt, holders, claim in ((None, 0, False), ("0", 0, False), ("1", 1, False), ("1", 0, True), ("2", 1, True),
                                       ("", 0, None), ("gone", 0, True)):
            with self.subTest(refcnt=refcnt, holders=holders), tempfile.TemporaryDirectory() as td:
                module = Path(td) / HELPER
                if refcnt is not None:
                    (module / "holders").mkdir(parents=True)
                    if refcnt != "gone":  # a kernel without that file cannot say it
                        (module / "refcnt").write_text(f"{refcnt}\n")
                for n in range(holders):
                    (module / "holders" / f"user{n}").touch()
                if claim is None:
                    self.assertRaises(ValueError, dma_retention.holds_claim, module)
                else:
                    self.assertEqual(dma_retention.holds_claim(module), claim)
                status = subprocess.run([sys.executable, "-I", str(TOOL), str(module)], check=False, capture_output=True)
                self.assertEqual(status.returncode, 0 if claim is False else 1)

    def test_only_what_this_run_put_in_is_owned_and_unloaded(self):
        with tempfile.TemporaryDirectory() as td:
            sysfs = Path(td)
            for there, fails, loads, owned in (
                    (False, None, [HELPER, "nvidia_rs"], [HELPER, "nvidia_rs"]),
                    (False, HELPER, [HELPER], []),
                    (False, "nvidia_rs", [HELPER, "nvidia_rs"], [HELPER]),
                    (True, None, ["nvidia_rs"], ["nvidia_rs"])):
                if there:
                    (sysfs / "module" / HELPER).mkdir(parents=True)
                with self.subTest(there=there, fails=fails):
                    calls, mine = [], []

                    def insmod(ko, *, _calls=calls, _fails=fails):
                        self.assertEqual(ko.parent, CORE.parent)
                        _calls.append(ko.stem)
                        if ko.stem == _fails:
                            raise OSError("File exists")

                    if fails:
                        self.assertRaises(OSError, dma_retention.load, CORE, insmod, mine, sysfs)
                    else:
                        dma_retention.load(CORE, insmod, mine, sysfs)
                    self.assertEqual((calls, mine), (loads, owned))
                    for stays in ("", *owned):
                        left, tried = list(owned), []
                        done = dma_retention.unload(left, lambda name, _t=tried, _s=stays: _t.append(name) or name != _s)
                        self.assertEqual(done, not stays)
                        self.assertEqual(left, owned[:owned.index(stays) + 1] if stays else [])
                        self.assertEqual(tried, owned[::-1][:len(owned) - len(left) + bool(stays)])


if __name__ == "__main__":
    unittest.main()
