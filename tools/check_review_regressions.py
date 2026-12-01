#!/usr/bin/env python3
"""Source-level regression gates for review findings on the stacked upstream merge.

Each check fails if the corresponding fix is removed:
  license  kernel-open/ and tests/ stay MIT / "Dual MIT/GPL" (no GPL-2.0 SPDX, no MODULE_LICENSE("GPL"))
  B1       NVLink peer PTEs use mmu_v2::peer_protection with nvlink_link_count in both directions
  B2       lookup_channel rejects runlist 0 (CE/video channels have no GR context buffers)
  B3       per-device DMA addresses, never PFN_PHYS, for RM sysmem and the replayable-fault ring
  B4       nv_rs_uvm_unmap_gpu_dev frees the device's cpu->dma entries
  B5       ManagedFaultMapper only reports Mapped when the (faulting) live tree was mapped
  B6       globals_mapped one-shot mapping, bar1_ext_bytes in bar1_identity_bytes, Result-returning lookups
"""
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
failures = []


def read(rel):
    return (ROOT / rel).read_text()


def need(ok, msg):
    if not ok:
        failures.append(msg)


def func_body(text, signature):
    start = text.find(signature)
    if start < 0:
        return ""
    brace = text.find("{", start)
    depth = 0
    for i in range(brace, len(text)):
        depth += text[i] == "{"
        depth -= text[i] == "}"
        if depth == 0:
            return text[brace : i + 1]
    return ""


GPL_SPDX = re.compile(r"SPDX-License-Identifier:\s*GPL-2\.0")
GPL_MODULE = re.compile(r'MODULE_LICENSE\(\s*"GPL"\s*\)')
for base in ("kernel-open", "tests"):
    for path in sorted((ROOT / base).rglob("*")):
        if path.suffix not in (".c", ".h") or not path.is_file():
            continue
        text = path.read_text(errors="replace")
        rel = path.relative_to(ROOT)
        need(not GPL_SPDX.search(text), f"license: GPL-2.0 SPDX in {rel}")
        need(not GPL_MODULE.search(text), f'license: MODULE_LICENSE("GPL") in {rel}')

ffi = read("src/nvidia/kernel/uvm_interface_ffi.rs")
need(
    len(re.findall(r"nvlink_link_count\(", ffi)) >= 3
    and "mmu_v2::peer_protection(" in ffi,
    "B1: uvm_interface_ffi.rs lost the nvlink_link_count / peer_protection peer-PTE logic",
)

node = read("src/nvidia/kernel/rmapi_node.rs")
lookup = func_body(node, "unsafe fn lookup_channel(")
need("info.runlist == 0" in lookup, "B2: lookup_channel lost the runlist==0 guard")
need("NvStatus" in node[node.find("fn lookup_channel") :][:600], "B6: lookup_channel must return Result")
need("fn channel_gpu_id(" in node, "B6: channel_gpu_id missing")
need("e.bar1_ext_bytes" in func_body(node, "fn bar1_identity_bytes("), "B6: bar1_identity_bytes ignores bar1_ext_bytes")

engine = read("src/nvidia/kernel/rmapi_engine.rs")
need("nv_rs_rmapi_os_page_phys" not in engine + ffi, "B3: PFN_PHYS-based nv_rs_rmapi_os_page_phys is back")
need(
    (engine + ffi).count("nv_rs_rmapi_os_page_dma") >= 3,
    "B3: nv_rs_rmapi_os_page_dma (per-device DMA address) lost from rmapi_engine.rs/uvm_interface_ffi.rs",
)
need("bar1_ext_bytes" in engine, "B6: bar1_ext_bytes field missing from LiveEngine")

uvm_c = read("kernel-open/nvidia/uvm_node.c")
unmap = func_body(uvm_c, "void nv_rs_uvm_unmap_gpu_dev(")
need("hash_del" in unmap and "nv_rs_uvm_cpu_dma_ht" in unmap, "B4: nv_rs_uvm_unmap_gpu_dev is a no-op")

uvm_rs = read("src/nvidia/kernel/uvm_node.rs")
mapper = func_body(uvm_rs, "fn map_fault_page(")
need(
    "mapped_faulting" in mapper and "FaultMapResult::Cancel" in mapper,
    "B5: map_fault_page may return Mapped although the live tree mapping failed",
)
need(uvm_rs.count("globals_mapped") >= 3, "B6: SysmemPageTree.globals_mapped one-shot mapping missing")

if failures:
    print("\n".join(failures))
    sys.exit(1)
print("review regression checks passed")
