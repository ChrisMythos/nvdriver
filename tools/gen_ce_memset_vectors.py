#!/usr/bin/env python3
"""Generate (or with --check, verify) src/nvidia/src/gpu/ce_memset_vectors.rs: the CeUtils
copy-engine memset stream, GPFIFO entries, progress extension, memset chunking, scrub runs and
scrubber wait targets as NVIDIA's own code computes them, for `nv_rs_core::gpu::ce_utils`.

The stock code is not transcribed. This script extracts the needed macros, types and functions
verbatim from open-gpu-kernel-modules 620.73.04 into two headers, compiles
tools/gen_ce_memset_vectors.c (stubs for the RM objects plus the cases) against them and the SDK
class headers, runs it, and writes its output. The sha256 of every stock file used is recorded in
the generated file, so --check fails when the tree differs as well as when the vectors do.

usage: gen_ce_memset_vectors.py [--check] [--tree OGKM_620]
The tree defaults to `$NV_RS_OGKM_620`, else ../nvdriver-refs/ogkm-620.73.04 next to the
repository (as tools/check_pointer_controls_620.py). Without the tree, --check prints SKIP.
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
OUT = ROOT / "src/nvidia/src/gpu/ce_memset_vectors.rs"
ORACLE = ROOT / "tools/gen_ce_memset_vectors.c"

CHANNEL_UTILS_H = "src/nvidia/inc/kernel/gpu/mem_mgr/channel_utils.h"
CHANNEL_UTILS_C = "src/nvidia/src/kernel/gpu/mem_mgr/channel_utils.c"
CE_UTILS_C = "src/nvidia/src/kernel/gpu/mem_mgr/ce_utils.c"
MEM_SCRUB_H = "src/nvidia/inc/kernel/gpu/mem_mgr/mem_scrub.h"
MEM_SCRUB_C = "src/nvidia/src/kernel/gpu/mem_mgr/mem_scrub.c"
G_MEM_MGR_H = "src/nvidia/generated/g_mem_mgr_nvoc.h"
G_MEM_DESC_H = "src/nvidia/generated/g_mem_desc_nvoc.h"
G_CE_UTILS_H = "src/nvidia/generated/g_ce_utils_nvoc.h"
SDK = "src/common/sdk/nvidia/inc"
SDK_HEADERS = [
    "nvtypes.h", "nvmisc.h", "nvstatus.h", "nvstatuscodes.h", "nvgputypes.h", "nvos.h",
    "class/cl906f.h", "class/clb0b5.h", "class/clc0b5.h", "class/clc1b5.h", "class/clc3b5.h",
    "class/clc5b5.h", "class/clc7b5.h", "class/clc8b5.h", "class/clc56f.h", "class/clc361.h",
    "ctrl/ctrl0050.h", "ctrl/ctrla06f/ctrla06fgpfifo.h",
]
CE_UTILS_SIZES_H = "src/nvidia/inc/kernel/gpu/mem_mgr/ce_utils_sizes.h"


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
    """A definition in stock style: the return type on its own line, then the name, then `(`."""
    hits = list(re.finditer(r"^(?:static\s+)?[A-Za-z_][\w \t*]*\n" + re.escape(name) + r"\s*\n\(", text, re.M))
    if len(hits) != 1:
        sys.exit(f"{where}: {len(hits)} definitions of {name}, expected 1")
    start = hits[0].start()
    body = text.index("{", hits[0].end())
    return text[start:matching_brace(text, body) + 1] + "\n"


def statement(text, lhs, where):
    """The one assignment `lhs = ...;` (it may span lines)."""
    return one(r"^\s*(" + re.escape(lhs) + r"\s*=[^;]*;)", text, f"{where} {lhs}") + "\n"


def extract(tree):
    def read(rel):
        return (tree / rel).read_text()

    cu_h, cu_c, ce_c = read(CHANNEL_UTILS_H), read(CHANNEL_UTILS_C), read(CE_UTILS_C)
    ms_h, ms_c = read(MEM_SCRUB_H), read(MEM_SCRUB_C)
    g_mm, g_md, g_ce = read(G_MEM_MGR_H), read(G_MEM_DESC_H), read(G_CE_UTILS_H)

    types = ["/* Extracted verbatim from open-gpu-kernel-modules 620.73.04 by gen_ce_memset_vectors.py. */\n"]
    # channel_utils.h:61-114, the push macros
    types.append(one(r"^#define RM_SUBCHANNEL\b.*?(?=^#define READ_CHANNEL_PAYLOAD_SEMA)", cu_h, CHANNEL_UTILS_H))
    types.append(one(r"^#define NV_CEUTILS_SEMA_PAGE_MAGIC\b.*?^#define NV_CEUTILS_SEMA_PAGE_PAYLOAD_OFFSET[^\n]*\n",
                     cu_h, CHANNEL_UTILS_H))
    types.append(one(r"^typedef void \(\*ChannelCompletionCallback\).*?^\} CHANNEL_PB_INFO;\n", cu_h, CHANNEL_UTILS_H))
    types.append(one(r"^typedef enum \{[^{}]*\} CHANNEL_KIND;\n", g_mm, G_MEM_MGR_H))
    for name in ("MEMUTIL_SCRUB_OFFSET_ALIGNMENT", "MEMUTIL_SCRUB_LINE_LENGTH_ALIGNMENT"):
        types.append(one(r"^#define " + name + r"\b[^\n]*\n", g_mm, G_MEM_MGR_H))
    types.append(one(r"^#define FORCE_VMMU_TRANSLATION\(.*?\\\n[^\n]*\n", g_md, G_MEM_DESC_H))
    types.append(one(r"^typedef struct\s*\{[^{}]*\} CEUTILS_MEMSET_PARAMS;\n", g_ce, G_CE_UTILS_H))
    for name in ("MEMSET_PATTERN", "SCRUB_MAX_BYTES_PER_LINE", "MAX_SCRUB_ITEMS"):
        types.append(one(r"^#define " + name + r"\b[^\n]*\n", ms_h, MEM_SCRUB_H))
    types.append(one(r"^typedef struct SCRUB_NODE \{.*?\} SCRUB_NODE, \*PSCRUB_NODE;\n", ms_h, MEM_SCRUB_H))

    funcs = ["/* Extracted verbatim from open-gpu-kernel-modules 620.73.04 by gen_ce_memset_vectors.py. */\n"]
    for name in ("channelSetupChannelBufferSizes", "channelAddHostSema", "channelPushSecureCopyProperties",
                 "channelFillCePb", "channelPushMemoryProperties", "channelPushMethod"):
        funcs.append(function(cu_c, name, CHANNEL_UTILS_C))
    # channelFillGpFifo (channel_utils.c:485-495): the entry and where it is written, without the
    # mapping, flush and doorbell around them.
    fill = function(cu_c, "channelFillGpFifo", CHANNEL_UTILS_C)
    funcs.append(
        "static void\noracleGpEntry(OBJCHANNEL *pChannel, NvU32 putIndex, NvU32 methodsLength,\n"
        "              NvU32 *pE0, NvU32 *pE1, size_t *pSlot)\n{\n"
        "    NvU32 *pGpEntry;\n    NvU32 GpEntry0;\n    NvU32 GpEntry1;\n    NvU64 pbPutOffset;\n"
        + "".join(statement(fill, lhs, CHANNEL_UTILS_C) for lhs in ("pbPutOffset", "GpEntry0", "GpEntry1", "pGpEntry"))
        + "    *pE0 = GpEntry0;\n    *pE1 = GpEntry1;\n"
        "    *pSlot = (size_t)((NvU8 *)pGpEntry - (NvU8 *)pChannel->pbCpuVA);\n}\n")
    for name in ("ceutilsMemset_IMPL", "ceutilsUpdateProgress_IMPL"):
        funcs.append(function(ce_c, name, CE_UTILS_C))
    for name in ("_scrubCombinePages", "scrubCheckAndWaitForSize"):
        funcs.append(function(ms_c, name, MEM_SCRUB_C))

    used = [CHANNEL_UTILS_H, CHANNEL_UTILS_C, CE_UTILS_C, MEM_SCRUB_H, MEM_SCRUB_C, G_MEM_MGR_H, G_MEM_DESC_H,
            G_CE_UTILS_H, CE_UTILS_SIZES_H] + [f"{SDK}/{h}" for h in SDK_HEADERS]
    return "".join(types), "".join(funcs), used


def generate(tree):
    types, funcs, used = extract(tree)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "ce_stock_types.h").write_text(types)
        (tmp / "ce_stock_extract.h").write_text(funcs)
        exe = tmp / "oracle"
        subprocess.run(["cc", "-std=gnu11", "-O0", "-Wall", "-Wextra", "-Werror",
                        "-I" + str(tmp), "-I" + str(tree / SDK), "-I" + str(tree / "src/nvidia/inc"),
                        str(ORACLE), "-o", str(exe)], check=True)
        body = subprocess.run([str(exe)], check=True, capture_output=True, text=True).stdout
    header = ["// Generated by tools/gen_ce_memset_vectors.py (tools/gen_ce_memset_vectors.c over the stock",
              "// open-gpu-kernel-modules 620.73.04 functions it extracts); do not edit.",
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
    if not (a.tree / CHANNEL_UTILS_C).is_file():
        if a.check:
            print(f"SKIP: no open-gpu-kernel-modules 620 tree at {a.tree} (set NV_RS_OGKM_620 or --tree)")
            return
        sys.exit(f"no open-gpu-kernel-modules 620 tree at {a.tree} (set NV_RS_OGKM_620 or --tree)")
    text = generate(a.tree)
    if a.check:
        if not OUT.is_file() or OUT.read_text() != text:
            sys.exit(f"{OUT.relative_to(ROOT)} differs from the stock C oracle; rerun tools/gen_ce_memset_vectors.py")
        print("ce_memset_vectors.rs matches the stock C oracle")
    else:
        OUT.write_text(text)
        print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
