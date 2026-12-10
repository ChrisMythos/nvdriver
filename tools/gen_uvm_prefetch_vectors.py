#!/usr/bin/env python3
"""Generate (or with --check, verify) src/nvidia/src/uvm/prefetch_vectors.rs: the pages stock nvidia-uvm 620.73.04
prefetches for a fault batch (uvm_perf_prefetch_compute_ats: the bitmap-tree heuristic with the 51% threshold), as
NVIDIA's own code computes them, for `nv_rs_core::uvm::managed::prefetch_compute`.

The stock code is not transcribed. This script extracts, verbatim from kernel-open/nvidia-uvm of
open-gpu-kernel-modules 620.73.04, the page index / region / page mask types (uvm_va_block_types.h), the region and
page-mask helpers (uvm_va_block.h), the perf-tree iterator macros (uvm_perf_utils.h), the bitmap-tree types and
traversal macro (uvm_perf_prefetch.h) and the heuristic itself (uvm_perf_prefetch.c), compiles
tools/gen_uvm_prefetch_vectors.c (the Linux bitmap library and the asserts as recording stubs, plus the cases) against
them, runs it, and writes its output. The sha256 of every stock file used is recorded in the generated file, so
--check fails when the tree differs as well as when the vectors do.

usage: gen_uvm_prefetch_vectors.py [--check] [--tree OGKM_620]
The tree defaults to `$NV_RS_OGKM_620`, else ../nvdriver-refs/ogkm-620.73.04 next to the repository. Without the
tree, --check prints SKIP.
"""
import argparse
import hashlib
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "src/nvidia/src/uvm/prefetch_vectors.rs"
ORACLE = ROOT / "tools/gen_uvm_prefetch_vectors.c"

UVM = "kernel-open/nvidia-uvm"
TYPES_H = f"{UVM}/uvm_va_block_types.h"
BLOCK_H = f"{UVM}/uvm_va_block.h"
UTILS_H = f"{UVM}/uvm_perf_utils.h"
PREFETCH_H = f"{UVM}/uvm_perf_prefetch.h"
PREFETCH_C = f"{UVM}/uvm_perf_prefetch.c"


def one(pattern, text, what, flags=re.M | re.S):
    found = re.findall(pattern, text, flags)
    if len(found) != 1:
        sys.exit(f"{what}: {len(found)} matches for {pattern!r}, expected 1")
    return found[0] if isinstance(found[0], str) else found[0][0]


def matching_brace(text, start):
    """Index of the brace closing the one at `start`, skipping comments, strings and chars."""
    depth, i, n = 0, start, len(text)
    while i < n:
        c = text[i]
        if text.startswith("//", i):
            i = text.index("\n", i)
        elif text.startswith("/*", i):
            i = text.index("*/", i) + 1
        elif c in "\"'":
            i += 1
            while text[i] != c:
                i += 2 if text[i] == "\\" else 1
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    sys.exit("unbalanced braces")


def function(text, name, where):
    """A definition in nvidia-uvm style: `[static ]type name(` at the start of a line, then its body."""
    hits = list(re.finditer(r"^(?:static\s+)?[A-Za-z_][\w \t*]*?\b" + re.escape(name) + r"\(", text, re.M))
    hits = [h for h in hits if text.index(";", h.end()) > text.index("{", h.end())]
    if len(hits) != 1:
        sys.exit(f"{where}: {len(hits)} definitions of {name}, expected 1")
    start = hits[0].start()
    body = text.index("{", hits[0].end())
    return text[start:matching_brace(text, body) + 1] + "\n\n"


def macro(text, name, where):
    """A `#define name` with its continuation lines."""
    return one(r"^(#define " + re.escape(name) + r"\b(?:[^\n]*\\\n)*[^\n]*\n)", text, where)


def extract(tree):
    def read(rel):
        return (tree / rel).read_text()

    types_h, block_h, utils_h = read(TYPES_H), read(BLOCK_H), read(UTILS_H)
    prefetch_h, prefetch_c = read(PREFETCH_H), read(PREFETCH_C)
    out = ["/* Extracted verbatim from open-gpu-kernel-modules 620.73.04 by gen_uvm_prefetch_vectors.py. */\n"]
    # uvm_va_block_types.h: uvm_page_index_t, uvm_va_block_region_t, uvm_page_mask_t
    out.append(one(r"^(#if \(2 \* PAGES_PER_UVM_VA_BLOCK\) <= NV_U8_MAX\n.*?^#endif\n)", types_h, TYPES_H))
    out.append(one(r"^(typedef struct\s*\{[^{}]*\} uvm_va_block_region_t;\n)", types_h, TYPES_H))
    out.append(one(r"^(typedef struct\s*\{[^{}]*\} uvm_page_mask_t;\n)", types_h, TYPES_H))
    # uvm_perf_prefetch.h: the bitmap tree, its iterator and the traversal
    out.append(one(r"^(typedef struct\s*\{[^{}]*\} uvm_perf_prefetch_bitmap_tree_t;\n)", prefetch_h, PREFETCH_H))
    out.append(one(r"^(typedef struct\s*\{[^{}]*\} uvm_perf_prefetch_bitmap_tree_iter_t;\n)", prefetch_h, PREFETCH_H))
    out.append(macro(prefetch_h, "uvm_perf_prefetch_bitmap_tree_traverse_counters", PREFETCH_H))
    # uvm_perf_utils.h: the leaf range of a traversal step
    for name in ("uvm_perf_tree_iter_max_leaves", "uvm_perf_tree_iter_leaf_range_start",
                 "uvm_perf_tree_iter_leaf_range"):
        out.append(macro(utils_h, name, UTILS_H))
    # uvm_va_block.h: regions and page masks
    for name in ("uvm_va_block_region", "uvm_va_block_region_num_pages", "uvm_page_mask_region_weight",
                 "uvm_page_mask_region_empty", "uvm_page_mask_region_fill", "uvm_page_mask_zero", "uvm_page_mask_or",
                 "uvm_page_mask_copy", "uvm_page_mask_shift_right", "uvm_page_mask_shift_left",
                 "uvm_va_block_first_page_in_mask", "uvm_va_block_next_page_in_mask"):
        out.append(function(block_h, name, BLOCK_H))
    out.append(macro(block_h, "for_each_va_block_page_in_region_mask", BLOCK_H))
    # uvm_perf_prefetch.c: the default threshold and the heuristic
    out.append(macro(prefetch_c, "UVM_PREFETCH_THRESHOLD_DEFAULT", PREFETCH_C))
    for name in ("uvm_perf_prefetch_bitmap_tree_iter_init", "uvm_perf_prefetch_bitmap_tree_iter_get_range",
                 "uvm_perf_prefetch_bitmap_tree_iter_get_count", "compute_prefetch_region",
                 "grow_fault_granularity_if_no_thrashing", "grow_fault_granularity", "init_bitmap_tree_from_region",
                 "compute_prefetch_mask", "uvm_perf_prefetch_enabled", "uvm_perf_prefetch_compute_ats"):
        out.append(function(prefetch_c, name, PREFETCH_C))
    return "".join(out), [TYPES_H, BLOCK_H, UTILS_H, PREFETCH_H, PREFETCH_C]


def generate(tree):
    extract_h, used = extract(tree)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "prefetch_stock_extract.h").write_text(extract_h)
        exe = tmp / "oracle"
        subprocess.run(["cc", "-std=gnu11", "-O0", "-Wall", "-Wextra", "-Werror", "-Wno-unused-function",
                        "-I" + str(tmp), str(ORACLE), "-o", str(exe)], check=True)
        body = subprocess.run([str(exe)], check=True, capture_output=True, text=True).stdout
    header = ["// Generated by tools/gen_uvm_prefetch_vectors.py (tools/gen_uvm_prefetch_vectors.c over the stock",
              "// open-gpu-kernel-modules 620.73.04 nvidia-uvm functions it extracts); do not edit.",
              "// Stock files (sha256):"]
    for rel in used:
        header.append(f"//   {hashlib.sha256((tree / rel).read_bytes()).hexdigest()}  {rel}")
    return "\n".join(header) + "\n\n" + body


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    p.add_argument("--tree", type=Path,
                   default=Path(os.environ.get("NV_RS_OGKM_620", ROOT.parent / "nvdriver-refs/ogkm-620.73.04")))
    a = p.parse_args()
    if not (a.tree / PREFETCH_C).is_file():
        if a.check:
            print(f"SKIP: no open-gpu-kernel-modules 620 tree at {a.tree} (set NV_RS_OGKM_620 or --tree)")
            return
        sys.exit(f"no open-gpu-kernel-modules 620 tree at {a.tree} (set NV_RS_OGKM_620 or --tree)")
    text = generate(a.tree)
    if a.check:
        if not OUT.is_file() or OUT.read_text() != text:
            sys.exit(f"{OUT.relative_to(ROOT)} differs from the stock C oracle; rerun tools/gen_uvm_prefetch_vectors.py")
        print("prefetch_vectors.rs matches the stock C oracle")
    else:
        OUT.write_text(text)
        print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
