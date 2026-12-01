"""The saved-workload checks must hold under normal and optimized Python."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[2] / "tools" / "summarize_native_hello.py"
EXPECTED = [
    "cuInit", "cuDeviceGetByPCIBusId", "cuCtxCreate_v2", "cuModuleLoad",
    "cuMemAlloc_v2", "cuMemsetD8_v2", "cuLaunchKernel", "cuCtxSynchronize",
    "cuMemcpyDtoH_v2", "cuMemFree_v2", "cuModuleUnload", "cuCtxDestroy_v2",
]


class NativeHelloOptimizedTests(unittest.TestCase):
    def summarize(self, *, truncated=False, workload_passed=True):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            capture, output = root / "capture.json", root / "output.json"
            events = [
                {"kind": "cuda_leave", "name": name, "result": 0}
                for name in EXPECTED
            ] + [{"kind": "stdout", "text": json.dumps({
                "passed": workload_passed, "verified_words": 64, "context_destroyed": True,
            })}]
            capture.write_text(json.dumps({
                "evidence_id": "fixture",
                "normalized_result": {
                    "state": "detached", "cleanup_error": None, "messages_truncated": truncated,
                    "source_sha256": "fixture", "messages": [
                        {"type": "send", "payload": event} for event in events
                    ],
                },
            }))
            result = subprocess.run([
                sys.executable, "-O", str(SCRIPT), str(capture), str(output),
            ], capture_output=True, text=True)
            return result, output.read_text() if output.exists() else None

    def test_optimized_python_rejects_bad_captures(self):
        for options, reason in (
            ({"truncated": True}, "messages were truncated"),
            ({"workload_passed": False}, "CUDA workload did not verify all 64 words"),
        ):
            with self.subTest(options=options):
                result, output = self.summarize(**options)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(reason, result.stderr)
                self.assertIsNone(output)

    def test_optimized_python_accepts_complete_capture(self):
        result, output = self.summarize()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(json.loads(output)["captured_workload_passed"])


if __name__ == "__main__":
    unittest.main()
