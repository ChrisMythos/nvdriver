"""Shared source-extraction and host-C test helpers for offline modeset/DRM tests."""

import re
import subprocess
import sys
import tempfile
import unittest
from collections.abc import Sequence
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
MODESET_INCLUDE_DIR = REPO_ROOT / "kernel-open/nvidia-modeset"
if str(REPO_ROOT / "tests/vm") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "tests/vm"))
from cc_helper import cc_cmd, run_probe  # noqa: F401


def extract_function(source: str, signature_prefix: str) -> str:
    """Extract a complete C function definition starting with signature_prefix."""
    pattern = re.compile(
        rf"(?m)^{re.escape(signature_prefix)}[^;]*?\n\{{[\s\S]*?\n\}}$"
    )
    match = pattern.search(source)
    if match is not None:
        return match.group(0)

    pos = 0
    while True:
        start = source.index(signature_prefix, pos)
        open_paren = source.index("(", start)
        depth = 0
        close_paren = -1
        for i in range(open_paren, len(source)):
            ch = source[i]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    close_paren = i
                    break
        if close_paren < 0:
            raise ValueError(f"Unmatched '(' in {signature_prefix}")
        after = source[close_paren + 1 :].lstrip()
        if after.startswith("{"):
            end = source.index("\n}\n", close_paren) + 3
            return source[start:end]
        pos = close_paren + 1


def extract_block(source: str, start_marker: str, end_marker: str) -> str:
    """Extract an inclusive substring between start_marker and end_marker."""
    start = source.index(start_marker)
    end = source.index(end_marker, start) + len(end_marker)
    return source[start:end]


def compile_and_run_c(
    case: unittest.TestCase,
    name: str,
    source: str,
    extra_cflags: Sequence[str] = (),
) -> None:
    """Compile a host-C test harness with strict warnings and run it."""
    with tempfile.TemporaryDirectory() as tmpdir:
        src_path = Path(tmpdir) / f"{name}.c"
        bin_path = Path(tmpdir) / name
        src_path.write_text(source, encoding="utf-8")
        compile_res = subprocess.run(
            [
                *cc_cmd(),
                "-std=gnu11",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{MODESET_INCLUDE_DIR}",
                *extra_cflags,
                str(src_path),
                "-o",
                str(bin_path),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        case.assertEqual(
            compile_res.returncode,
            0,
            f"compile failed:\nSTDOUT:\n{compile_res.stdout}\nSTDERR:\n{compile_res.stderr}",
        )
        run_res = subprocess.run([str(bin_path)], check=False, capture_output=True, text=True)
        case.assertEqual(
            run_res.returncode,
            0,
            f"test binary failed:\nSTDOUT:\n{run_res.stdout}\nSTDERR:\n{run_res.stderr}",
        )
