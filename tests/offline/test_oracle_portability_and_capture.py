"""Offline unit tests for oracle portability and capture/comparison tools."""
from __future__ import annotations

import ctypes
import importlib.util
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]


def _load(rel_path: str, module_name: str):
    path = ROOT / rel_path
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestOraclePortabilityAndCapture(unittest.TestCase):
    def test_uvm_ioctl_layout_resolves_env_and_rejects_bad_flag(self):
        mod = _load("tools/check_uvm_ioctl_layout.py", "check_uvm_ioctl_layout")
        with tempfile.TemporaryDirectory() as td:
            tree = Path(td)
            (tree / "nvidia-uvm").mkdir(parents=True)
            (tree / "common/inc").mkdir(parents=True)
            (tree / "nvidia-uvm/uvm.c").write_text("// stub\n")
            with mock.patch.dict(os.environ, {"NV_RS_KERNEL_SRC": str(tree)}, clear=False):
                trees = mod.resolve_source_trees()
            self.assertEqual(trees[0][0], "env")
            self.assertEqual(trees[0][1], tree)
        with self.assertRaises(SystemExit) as ctx:
            mod.main(["--unknown-flag"])
        self.assertEqual(ctx.exception.code, 2)

    def test_uvm_ioctl_layout_620_records_main_and_tools_routes(self):
        mod = _load("tools/check_uvm_ioctl_layout.py", "check_uvm_ioctl_layout")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            uvm = root / "kernel-open/nvidia-uvm"
            uvm.mkdir(parents=True)
            (root / "kernel-open/common/inc").mkdir(parents=True)
            (uvm / "uvm.c").write_text(
                "UVM_ROUTE_CMD_STACK_INIT_CHECK(UVM_FREE, uvm_api_free);\n")
            (uvm / "uvm_tools.c").write_text(
                "UVM_ROUTE_CMD_STACK_NO_INIT_CHECK(UVM_TOOLS_ENABLE_COUNTERS, f);\n")
            (uvm / "uvm_linux_ioctl.h").write_text(
                "typedef unsigned long long NvU64; typedef unsigned int NV_STATUS;\n"
                "#define UVM_FREE 0x22\n"
                "typedef struct { NvU64 base; NV_STATUS rmStatus; } UVM_FREE_PARAMS;\n"
                "#define UVM_TOOLS_ENABLE_COUNTERS 0x3c\n"
                "typedef struct { NvU64 counterTypeFlags; NV_STATUS rmStatus; }"
                " UVM_TOOLS_ENABLE_COUNTERS_PARAMS;\n"
                "typedef struct { char gpuUuid[16]; unsigned gpuMappingType, gpuCachingType,"
                " gpuFormatType, gpuElementBits, gpuCompressionType; }"
                " UvmGpuMappingAttributes;\n"
                "#define UVM_DEINITIALIZE 0x30000002\n#define UVM_MAX_GPUS 0x100\n"
                "#define UVM_INIT_FLAGS_MASK 0x7ULL\n")
            with mock.patch.dict(os.environ, {"NV_RS_OGKM_620": str(root)}, clear=False):
                tree = mod.resolve_source_tree_620()
            self.assertEqual(tree, root / "kernel-open")
            text = mod.layout(uvm, root / "kernel-open/common/inc", mod.FIELDS_620, 1, 1)
        self.assertEqual(text.splitlines()[:5], [
            "ioctl 22 UVM_FREE 10 8 1 0",
            "field UVM_FREE base 0 8",
            "field UVM_FREE rmStatus 8 4",
            "tools 3c UVM_TOOLS_ENABLE_COUNTERS 10 8 0 0",
            "attributes 24",
        ])
        self.assertIn("constant UVM_INIT_FLAGS_MASK 7", text)
        with mock.patch.dict(os.environ, {"NV_RS_OGKM_620": ""}, clear=False):
            with self.assertRaises(SystemExit) as ctx:
                mod.main(["--abi", "620"])
        self.assertIn("NV_RS_OGKM_620", str(ctx.exception.code))

    def test_tlb_and_system_time_oracles_honor_env_override(self):
        tlb = _load("tools/check_gv100_tlb_oracle.py", "check_gv100_tlb_oracle")
        systime = _load("tools/check_system_time_source.py", "check_system_time_source")
        with tempfile.TemporaryDirectory() as td:
            tree = Path(td)
            (tree / "nvidia-uvm").mkdir(parents=True)
            (tree / "nvidia").mkdir(parents=True)
            (tree / "nvidia-uvm/uvm_pascal_host.c").write_text("")
            (tree / "nvidia/os-interface.c").write_text("")
            with mock.patch.dict(os.environ, {"NV_RS_KERNEL_SRC": str(tree)}, clear=False):
                self.assertEqual(tlb.resolve_uvm_source_dir(), tree / "nvidia-uvm")
                self.assertEqual(
                    systime.resolve_original_os_interface(),
                    tree / "nvidia/os-interface.c",
                )

    def test_compare_software_controls_label_normalization_is_single_pass(self):
        mod = _load("tools/compare_software_controls.py", "compare_software_controls")
        mapping = {0xC1: 0xC2, 0xC2: 0xC3}
        # Single-pass boundary-aware replacement must not chain 0xc1->0xc2->0xc3
        # and must not corrupt longer hex tokens like 0xc10.
        self.assertEqual(
            mod.normalize_label("alloc 0xc1 next 0xc2 keep 0xc10", mapping),
            "alloc 0xc2 next 0xc3 keep 0xc10",
        )
        # Unknown ioctl kind reports an issue instead of crashing with KeyError.
        rec = {
            "request": "0xc01046ff",
            "input_top": "00" * 16,
            "response": "00" * 16,
            "linux_errno": 0,
            "status": 0,
            "label": "unknown",
        }
        cases = mod.compare_records({"records": [rec]}, {"records": [rec]})
        self.assertEqual(len(cases), 1)
        self.assertFalse(cases[0]["passed"])
        self.assertTrue(any("unsupported ioctl kind" in issue for issue in cases[0]["issues"]))

    def test_cuda_basic_binds_64bit_argtypes(self):
        mod = _load("tools/ioctl_capture/cuda_basic.py", "ioctl_capture_cuda_basic")

        class FakeFn:
            argtypes = None
            restype = None

        class FakeCuda:
            def __init__(self):
                for name in (
                    "cuInit",
                    "cuDeviceGet",
                    "cuCtxCreate_v2",
                    "cuMemAlloc_v2",
                    "cuMemcpyHtoD_v2",
                    "cuMemcpyDtoH_v2",
                    "cuCtxSynchronize",
                    "cuMemFree_v2",
                    "cuCtxDestroy_v2",
                ):
                    setattr(self, name, FakeFn())

        fake = mod._bind_cuda(FakeCuda())
        self.assertEqual(fake.cuMemAlloc_v2.argtypes[1], ctypes.c_size_t)
        self.assertEqual(fake.cuMemcpyHtoD_v2.argtypes, [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t])
        self.assertEqual(fake.cuMemcpyDtoH_v2.argtypes, [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t])
        self.assertEqual(fake.cuMemFree_v2.argtypes, [ctypes.c_uint64])


if __name__ == "__main__":
    unittest.main()
