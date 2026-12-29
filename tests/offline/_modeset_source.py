"""Shared source-extraction helpers for offline modeset/DRM tests."""

import re
import sys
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
