#!/usr/bin/env python3
"""Compare the selected NVIDIA open-module headers with nvdriver's 620 constants."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

OPEN_GPU_ROOT = os.environ.get("OPEN_GPU_ROOT", "/home/geodd/open-gpu-kernel-modules")
EXPECTED_SOURCE_VERSION = "620.70.06"

C_PROBE = r"""
#include <stdio.h>
#include <stdint.h>
#include <stddef.h>

typedef uint8_t  NvU8;
typedef uint16_t NvU16;
typedef uint32_t NvU32;
typedef uint64_t NvU64;
typedef uint32_t NV_STATUS;
typedef size_t   NvLength;
typedef uint8_t  NvBool;
#define NV_INLINE inline
#define NV_ABI_STABLE
#define NVBIT(n) (1U << (n))
#define NV_OFFSETOF(s, m) offsetof(s, m)
#define ct_assert(x) _Static_assert(x, #x)
#define DRF_SHIFT(drf) (0 ? drf)
#define DRF_MASK(drf) (0xFFFFFFFFU >> (31 - ((1 ? drf) - (0 ? drf))))
#define REF_NUM(drf, n) (((NvU32)(n) & DRF_MASK(drf)) << DRF_SHIFT(drf))
#define REF_DEF(drf, d) REF_NUM(drf, drf##d)
#define REF_VAL(drf, v) (((NvU32)(v) >> DRF_SHIFT(drf)) & DRF_MASK(drf))

#include "mctp_format.h"
#include "nvdm_format.h"
#include "gsp/gsp_fw_wpr_meta.h"
#include "vgpu/rpc_global_enums.h"
#include "gmcapi/gmcapi_base.h"

int main(void) {
    printf("{\n");
    printf("  \"mctp_transport_1_1_0_0_0\": %u,\n", mctpCreateTransportHeader(1, 1, 0, 0, 0));
    printf("  \"mctp_nvdm_rm_rpc\": %u,\n", mctpCreateNvdmHeader(NVDM_TYPE_RM_RPC));
    printf("  \"mctp_nvdm_gmcapi\": %u,\n", mctpCreateNvdmHeader(NVDM_TYPE_GMCAPI));
    printf("  \"nvdm_type_rm_rpc\": %u,\n", (unsigned)NVDM_TYPE_RM_RPC);
    printf("  \"nvdm_type_gmcapi\": %u,\n", (unsigned)NVDM_TYPE_GMCAPI);
    printf("  \"sizeof_gmcapi_header\": %zu,\n", sizeof(GMCAPI_HEADER));
    printf("  \"gmcapi_cmd_gsp_init\": %u,\n", (unsigned)GMCAPI_CMD_GSP_INIT);
    printf("  \"gmcapi_cmd_exec_bl\": %u,\n", (unsigned)GMCAPI_CMD_EXEC_GENERIC_BOOTLOADER);
    printf("  \"gmcapi_cmd_exec_hs\": %u,\n", (unsigned)GMCAPI_CMD_EXEC_HS_BINARY);
    printf("  \"gmcapi_cmd_suspend\": %u,\n", (unsigned)GMCAPI_CMD_GSP_SUSPEND);
    printf("  \"gmcapi_cmd_resume_done\": %u,\n", (unsigned)GMCAPI_CMD_GSP_RESUME_DONE);
    printf("  \"gmcapi_resp_flag\": %u,\n", (unsigned)GMCAPI_HEADER_COMMAND_FLAGS_RESPONSE);
    printf("  \"sizeof_wpr_meta\": %zu,\n", sizeof(GspFwWprMeta));
    printf("  \"offsetof_paging_config\": %zu,\n", offsetof(GspFwWprMeta, pagingConfig));
    printf("  \"wpr_flag_nvle\": %u,\n", (unsigned)GSP_FW_FLAGS_MULTI_GPU_NVLE_ENABLED);
    printf("  \"rpc_num_functions\": %u,\n", (unsigned)NV_VGPU_MSG_FUNCTION_NUM_FUNCTIONS);
    printf("  \"rpc_num_events\": %u,\n", (unsigned)NV_VGPU_MSG_EVENT_NUM_EVENTS);
    printf("  \"rpc_bind_bar2\": %u,\n", (unsigned)NV_VGPU_MSG_EVENT_BIND_BAR2);
    printf("  \"rpc_send_guest_stun\": %u\n", (unsigned)NV_VGPU_MSG_FUNCTION_SEND_GUEST_STUN_COMPLETION);
    printf("}\n");
    return 0;
}
"""

EXPECTED_RUST = {
    "mctp_transport_1_1_0_0_0": 0xC0000001,
    "mctp_nvdm_rm_rpc": 0x2510DE7E,
    "mctp_nvdm_gmcapi": 0x2610DE7E,
    "nvdm_type_rm_rpc": 0x25,
    "nvdm_type_gmcapi": 0x26,
    "sizeof_gmcapi_header": 40,
    "gmcapi_cmd_gsp_init": 0x00010001,
    "gmcapi_cmd_exec_bl": 0x00010002,
    "gmcapi_cmd_exec_hs": 0x00010003,
    "gmcapi_cmd_suspend": 0x00010004,
    "gmcapi_cmd_resume_done": 0x00010005,
    "gmcapi_resp_flag": 0x01000000,
    "sizeof_wpr_meta": 256,
    "offsetof_paging_config": 0xF2,
    "wpr_flag_nvle": 8,
    "rpc_num_functions": 233,
    "rpc_num_events": 0x102E,
    "rpc_bind_bar2": 0x1024,
    "rpc_send_guest_stun": 232,
}


def main() -> int:
    root = Path(OPEN_GPU_ROOT).resolve()
    includes = (
        root / "src/nvidia/arch/nvalloc/common/inc",
        root / "src/nvidia/inc/kernel",
        root / "src/nvidia/interface",
    )
    report = {
        "name": "gsp_620_70_06_c_header_parity",
        "source_tree": str(root),
        "source_version": None,
        "header_sha256": {},
    }

    def unavailable(reason):
        print(json.dumps({**report, "status": "skipped", "passed": False, "error": reason}))
        return 2

    def failed(reason, **details):
        print(json.dumps({**report, "status": "failed", "passed": False, "error": reason, **details}))
        return 1

    try:
        version = re.search(
            r"^[ \t]*NVIDIA_VERSION[ \t]*:?=[ \t]*([0-9]+(?:\.[0-9]+)+)[ \t]*(?:#.*)?$",
            (root / "version.mk").read_text(encoding="utf-8"),
            re.MULTILINE,
        )
        if version is None:
            return unavailable("version.mk has no NVIDIA_VERSION")
        report["source_version"] = version.group(1)
        if report["source_version"] != EXPECTED_SOURCE_VERSION:
            return unavailable(
                f"expected NVIDIA_VERSION {EXPECTED_SOURCE_VERSION}, found {report['source_version']}"
            )

        # Resolve the probe's quoted includes in the same order as gcc.
        for name in re.findall(r'^#include "([^"]+)"', C_PROBE, re.MULTILINE):
            header = next((directory / name for directory in includes
                           if (directory / name).is_file()), None)
            if header is None:
                return unavailable(f"missing probe header {name}")
            report["header_sha256"][str(header.relative_to(root))] = hashlib.sha256(
                header.read_bytes()
            ).hexdigest()
    except (OSError, UnicodeError) as exc:
        return unavailable(f"cannot read source tree: {exc}")

    with tempfile.TemporaryDirectory() as td:
        src = os.path.join(td, "probe.c")
        exe = os.path.join(td, "probe")
        with open(src, "w", encoding="utf-8") as f:
            f.write(C_PROBE)
        cmd = [
            "gcc",
            "-O2",
            *(f"-I{directory}" for directory in includes),
            src,
            "-o",
            exe,
        ]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True)
        except (OSError, UnicodeError) as exc:
            return failed(f"cannot run C compiler: {exc}")
        if res.returncode != 0:
            return failed("C probe failed to compile", gcc_stderr=res.stderr)
        try:
            c_vals = json.loads(subprocess.check_output([exe], text=True))
        except (OSError, ValueError, subprocess.CalledProcessError) as exc:
            return failed(f"cannot read C probe result: {exc}")
        if not isinstance(c_vals, dict):
            return failed("C probe result is not a JSON object")

    diffs = []
    for k, want in EXPECTED_RUST.items():
        got = c_vals.get(k)
        if got != want:
            diffs.append({"field": k, "rust": want, "c_620": got})

    result = {
        **report,
        "status": "failed" if diffs else "passed",
        "passed": len(diffs) == 0,
        "checked_fields": len(EXPECTED_RUST),
        "diffs": diffs,
    }
    print(json.dumps(result, indent=2))
    return 0 if not diffs else 1


if __name__ == "__main__":
    sys.exit(main())
