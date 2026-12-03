#!/usr/bin/env python3
"""Generate (or with --check, verify) src/nvidia/src/uvm/r620_nonreplay_vectors.rs: the layout of the non-replayable
client shadow fault buffer's queue and registration parameters, the CHRAM clear's register values, and traces of the
stock circular queue (a GSP-RM-side push with `circularQueuePushNonManaged_IMPL` copying through a
`_kgmmuClientShadowBufferQueueCopyData`-shaped context, interleaved with UVM's pops through
`circularQueuePopAndCopyNonManaged_IMPL`), for `nv_rs_core::uvm::r620_nonreplay` (managed plan stage S4a).

The stock code is not transcribed. This script extracts, verbatim from open-gpu-kernel-modules 620.73.04, the
`QueueContext` and `Queue` types (src/nvidia/inc/libraries/containers/queue.h), the queue functions it uses
(src/nvidia/src/libraries/containers/queue.c), the REGISTER/UNREGISTER_CLIENT_SHADOW_FAULT_BUFFER parameter types
(ctrl2080internal.h) and the CHRAM / runlist doorbell fields (kernel-open/nvidia-uvm/hwref/ampere/ga100/dev_runlist.h),
compiles tools/gen_uvm_nr_queue_vectors.c against them, runs it and writes its output. The sha256 of every stock file
used is recorded in the generated file, so --check fails when the tree differs as well as when the vectors do.

usage: gen_uvm_nr_queue_vectors.py [--check] [--tree OGKM_620]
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
OUT = ROOT / "src/nvidia/src/uvm/r620_nonreplay_vectors.rs"
ORACLE = ROOT / "tools/gen_uvm_nr_queue_vectors.c"

QUEUE_H = "src/nvidia/inc/libraries/containers/queue.h"
QUEUE_C = "src/nvidia/src/libraries/containers/queue.c"
CTRL_H = "src/common/sdk/nvidia/inc/ctrl/ctrl2080/ctrl2080internal.h"
RUNLIST_H = "kernel-open/nvidia-uvm/hwref/ampere/ga100/dev_runlist.h"


def one(pattern, text, what, flags=re.M | re.S):
    found = re.findall(pattern, text, flags)
    if len(found) != 1:
        sys.exit(f"{what}: {len(found)} matches for {pattern!r}, expected 1")
    return found[0] if isinstance(found[0], str) else found[0][0]


def matching_brace(text, start):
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
    """A queue.c-style definition: optional `static` line, `type name` line, the parameter list, then the body."""
    hits = [m for m in re.finditer(r"^[A-Za-z_][\w \t*]*\b" + re.escape(name) + r"\s*\(", text, re.M)
            if text.index(";", m.end()) > text.index("{", m.end())]
    if len(hits) != 1:
        sys.exit(f"{where}: {len(hits)} definitions of {name}, expected 1")
    start = hits[0].start()
    prev = text.rfind("\n", 0, start - 1)
    if text[prev + 1:start].strip() == "static":
        start = prev + 1
    body = text.index("{", hits[0].end())
    return text[start:matching_brace(text, body) + 1] + "\n\n"


def extract(tree):
    def read(rel):
        return (tree / rel).read_text()

    queue_h, queue_c, ctrl_h, runlist_h = read(QUEUE_H), read(QUEUE_C), read(CTRL_H), read(RUNLIST_H)
    out = ["/* Extracted verbatim from open-gpu-kernel-modules 620.73.04 by gen_uvm_nr_queue_vectors.py. */\n"]
    out.append(one(r"^(struct Queue;\nstruct QueueContext;\n)", queue_h, QUEUE_H))
    out.append(one(r"^(typedef void QueueCopyData\(.*?\);\n)", queue_h, QUEUE_H))
    out.append(one(r"^(typedef struct QueueContext \{.*?\} QueueContext;\n)", queue_h, QUEUE_H))
    out.append(one(r"^(typedef struct Queue \{.*?\} Queue;\n)", queue_h, QUEUE_H))
    out.append(one(r"^(#define MEM_WR\(a, d\)[^\n]*\n)", queue_c, QUEUE_C))
    out.append(one(r"^(#define MEM_RD\(v, a\)[^\n]*\n)", queue_c, QUEUE_C))
    for name in ("circularQueueInitCommon", "queueGetCount", "circularQueueInitNonManaged_IMPL",
                 "circularQueuePushNonManaged_IMPL", "circularQueuePopAndCopyNonManaged_IMPL"):
        out.append(function(queue_c, name, QUEUE_C))
    out.append(one(r"^(#define NV2080_CTRL_INTERNAL_GMMU_CLIENT_SHADOW_FAULT_BUFFER_MAX_PAGES[^\n]*\n)", ctrl_h,
                   CTRL_H))
    out.append(one(r"^(#define NV2080_CTRL_FAULT_BUFFER_NON_REPLAYABLE\s[^\n]*\n)", ctrl_h, CTRL_H))
    out.append(one(r"^(#define NV2080_CTRL_CMD_INTERNAL_GMMU_REGISTER_CLIENT_SHADOW_FAULT_BUFFER\s[^\n]*\n)", ctrl_h,
                   CTRL_H))
    out.append(one(r"^(#define NV2080_CTRL_CMD_INTERNAL_GMMU_UNREGISTER_CLIENT_SHADOW_FAULT_BUFFER\s[^\n]*\n)", ctrl_h,
                   CTRL_H))
    out.append(one(r"^(typedef struct NV2080_CTRL_INTERNAL_GMMU_REGISTER_CLIENT_SHADOW_FAULT_BUFFER_PARAMS \{.*?\} "
                   r"NV2080_CTRL_INTERNAL_GMMU_REGISTER_CLIENT_SHADOW_FAULT_BUFFER_PARAMS;\n)", ctrl_h, CTRL_H))
    out.append(one(r"^(typedef struct NV2080_CTRL_INTERNAL_GMMU_UNREGISTER_CLIENT_SHADOW_FAULT_BUFFER_PARAMS \{.*?\} "
                   r"NV2080_CTRL_INTERNAL_GMMU_UNREGISTER_CLIENT_SHADOW_FAULT_BUFFER_PARAMS;\n)", ctrl_h, CTRL_H))
    for name in ("NV_CHRAM_CHANNEL", "NV_CHRAM_CHANNEL_PBDMA_FAULTED", "NV_CHRAM_CHANNEL_PBDMA_FAULTED_TRUE",
                 "NV_CHRAM_CHANNEL_ENG_FAULTED", "NV_CHRAM_CHANNEL_ENG_FAULTED_TRUE",
                 "NV_CHRAM_CHANNEL_UPDATE_RESET_PBDMA_FAULTED", "NV_CHRAM_CHANNEL_UPDATE_RESET_ENG_FAULTED",
                 "NV_RUNLIST_INTERNAL_DOORBELL", "NV_RUNLIST_INTERNAL_DOORBELL_CHID"):
        out.append(one(r"^(#define " + re.escape(name) + r"(?:\(i\))?\s[^\n]*\n)", runlist_h, RUNLIST_H))
    return "".join(out), [QUEUE_H, QUEUE_C, CTRL_H, RUNLIST_H]


def generate(tree):
    extract_h, used = extract(tree)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "nr_stock_extract.h").write_text(extract_h)
        exe = tmp / "oracle"
        subprocess.run(["cc", "-std=gnu11", "-O0", "-Wall", "-Wextra", "-Werror", "-Wno-unused-function",
                        "-Wno-unused-parameter", "-I" + str(tmp), str(ORACLE), "-o", str(exe)], check=True)
        body = subprocess.run([str(exe)], check=True, capture_output=True, text=True).stdout
    header = ["// Generated by tools/gen_uvm_nr_queue_vectors.py (tools/gen_uvm_nr_queue_vectors.c over the stock",
              "// open-gpu-kernel-modules 620.73.04 code and headers it extracts); do not edit.",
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
    if not (a.tree / QUEUE_C).is_file():
        if a.check:
            print(f"SKIP: no open-gpu-kernel-modules 620 tree at {a.tree} (set NV_RS_OGKM_620 or --tree)")
            return
        sys.exit(f"no open-gpu-kernel-modules 620 tree at {a.tree} (set NV_RS_OGKM_620 or --tree)")
    text = generate(a.tree)
    if a.check:
        if not OUT.is_file() or OUT.read_text() != text:
            sys.exit(f"{OUT.relative_to(ROOT)} differs from the stock C oracle; rerun tools/gen_uvm_nr_queue_vectors.py")
        print("r620_nonreplay_vectors.rs matches the stock C oracle")
    else:
        OUT.write_text(text)
        print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
