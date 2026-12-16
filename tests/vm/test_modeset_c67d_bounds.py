"""Record C67D core usage and cursor method payloads without a display device."""

import ctypes
from pathlib import Path
import re
import subprocess
import tempfile
import unittest

SOURCE = Path(__file__).resolve().parents[2] / "kernel-open/nvidia-modeset/nvidia_rs_modeset.c"

MOCK = r"""
#include <assert.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
typedef uint32_t u32;
typedef uint64_t u64;
#define __iomem
#define NV_RS_KMS_MAX_HEADS 4
struct nv_rs_modeset_dma_buf { void *cpu_va; };
struct nv_rs_kms_head_state {
    u32 hw_dpy_id;
    u32 hw_sor;
    bool hw_win_owned;
    bool crc_notifier_ready;
};
struct nv_rs_kms_device {
    struct { u32 core_channel_class; } caps;
    bool hw_channels_ready;
    void *disp_bar0;
    struct nv_rs_modeset_dma_buf core_pb;
    u32 core_put;
    struct nv_rs_kms_head_state heads[NV_RS_KMS_MAX_HEADS];
};
static inline bool nvdisp_core_is_c9_plus(const struct nv_rs_kms_device *dev) {
    return dev->caps.core_channel_class >= 0xc97dU;
}
struct memory { bool is_vidmem; u64 vram_offset; u32 rm_ctxdma_handle; };
struct nv_rs_kms_head_commit { struct memory *cursor_mem; u32 cursor_w; u32 dpy_id; };
static u32 payload[0x3000 / 4];
static u32 written[0x3000 / 4];
static void nvdisp_pb_push1(struct nv_rs_modeset_dma_buf *pb, u32 *put, u32 method, u32 word) {
    (void)pb; (void)put;
    assert((method & 3U) == 0U);
    if ((method / 4) < (sizeof(payload) / sizeof(payload[0]))) {
        payload[method / 4] = word;
        written[method / 4] = 1U;
    }
}
static bool nvdisp_pb_make_room(void *ctrl, struct nv_rs_modeset_dma_buf *pb, u32 *put, u32 bytes) {
    (void)ctrl; (void)pb; (void)put; (void)bytes;
    return true;
}
static void kms_audio_disable_head(struct nv_rs_kms_device *dev, struct nv_rs_kms_head_state *hs, bool pre) {
    (void)dev; (void)hs; (void)pre;
}
static void nvdisp_pb_kickoff(void *ctrl, u32 put) { (void)ctrl; (void)put; }
static bool nvdisp_pb_wait_idle(void *ctrl, u32 put) { (void)ctrl; (void)put; return true; }
"""


def function(source, prefix):
    start = source.index(prefix)
    return source[start:source.index("\n}", start) + 2]


class CoreBoundsTests(unittest.TestCase):
    def test_recorded_method_payloads(self):
        source = SOURCE.read_text()
        defines = "\n".join(line for line in source.splitlines() if line.startswith("#define NVDISP_"))
        cursor = function(source, "static void kms_hw_push_cursor_core(")
        detach = function(source, "static bool kms_hw_detach_head_core(struct nv_rs_kms_device *dev, u32 head)\n{")
        commit = function(source, "static int kms_hw_commit_head(")
        # Extract the contiguous production bounds-emission block (with all class
        # guards intact) from kms_hw_commit_head(), plus run the full production
        # kms_hw_detach_head_core() and kms_hw_push_cursor_core() separately.
        selects = "\n".join(
            line for line in commit.splitlines()
            if "bool is_c57d_plus =" in line
        )
        block_start = commit.index("NVDISP_CORE_WIN_SET_CTRL_BASE + win * 0x80U, head & 0xfU);")
        block_start = commit.rindex("nvdisp_pb_push1(", 0, block_start)
        block_end = commit.index("NVDISP_HEAD_SET_USAGE_BOUNDS", block_start)
        block_end = commit.index(";", block_end) + 1
        bounds_block = commit[block_start:block_end]
        for method_name in (
            "NVDISP_CORE_WIN_FMT_BOUNDS_OFF",
            "NVDISP_CORE_WIN_USAGE_BOUNDS_OFF",
            "NVDISP_HEAD_SET_USAGE_BOUNDS",
        ):
            self.assertIn(method_name, bounds_block)
        self.assertIn("NVDISP_HEAD_SET_CTRL_CURSOR", detach)
        wrapper = r"""
u32 run(unsigned int core, unsigned int width, unsigned int cursor_width, unsigned int method) {
    static u32 dummy_pb[16];
    static u32 dummy_bar0[16];
    struct nv_rs_kms_device device;
    struct nv_rs_kms_device *dev = &device;
    struct { u32 hdisplay; } mode = {width}, *m = &mode;
    struct memory mem = {true, 0x10000, 0x1234};
    struct nv_rs_kms_head_commit commit_val = {cursor_width ? &mem : 0, cursor_width, 1U};
    struct nv_rs_kms_head_commit *commit = &commit_val;
    u32 head = 0U, hbase = 0x2000U, win = 0U, sor = 0U, sor_proto = 0U;
    u32 ctrl_or = 0U, pclk_lo = 0U, pclk_hi = 0U;
    (void)m; (void)sor; (void)sor_proto; (void)ctrl_or; (void)pclk_lo; (void)pclk_hi;
    memset(&device, 0, sizeof(device));
    device.caps.core_channel_class = core;
    device.hw_channels_ready = true;
    device.disp_bar0 = dummy_bar0;
    device.core_pb.cpu_va = dummy_pb;
    memset(payload, 0, sizeof(payload));
    memset(written, 0, sizeof(written));
    if (method == hbase + NVDISP_HEAD_SET_CTRL_CURSOR) {
        if (!kms_hw_detach_head_core(dev, head))
            return 0xdeadbeefU;
        if (!written[method / 4])
            return 0xdeadbeefU;
        return payload[method / 4];
    }
    if (method == 0) {
        kms_hw_push_cursor_core(dev, hbase, commit);
        method = hbase + NVDISP_HEAD_SET_CTRL_CURSOR;
        if (!written[method / 4])
            return 0xdeadbeefU;
        return payload[method / 4];
    }
    {
""" + selects + "\n" + bounds_block + r"""
    }
    if (!written[(NVDISP_CORE_WIN_SET_CTRL_BASE + NVDISP_CORE_WIN_FMT_BOUNDS_OFF) / 4] ||
        !written[(NVDISP_CORE_WIN_SET_CTRL_BASE + NVDISP_CORE_WIN_USAGE_BOUNDS_OFF) / 4] ||
        !written[(hbase + NVDISP_HEAD_SET_USAGE_BOUNDS) / 4])
        return 0xdeadbeefU;
    if (!written[method / 4])
        return 0xdeadbeefU;
    return payload[method / 4];
}
"""
        disabled = "static u32 nvdisp_cursor_ctrl_disabled("
        program = "\n".join((MOCK, defines, function(source, "static u32 nvdisp_cursor_size_code("),
                             function(source, disabled) if disabled in source else "",
                             cursor, detach, wrapper))
        with tempfile.TemporaryDirectory() as tmp:
            lib = Path(tmp) / "record.so"
            subprocess.run(["cc", "-shared", "-fPIC", "-Wall", "-Werror", "-x", "c",
                            "-", "-o", lib], input=program, text=True, check=True)
            run = ctypes.CDLL(str(lib)).run
            run.argtypes = [ctypes.c_uint32] * 4
            run.restype = ctypes.c_uint32
            for core in (0xc57d, 0xc67d, 0xc77d):
                for width in (640, 1920, 3840, 16384):
                    for method, expected in [(0x1004, 0x0e), (0x1010, 0x10110000 | (width + 22)),
                                             (0x2030, 0x1014), (0x209c, 0xcf), (0, 0xcf)]:
                        with self.subTest(core=hex(core), width=width, method=method):
                            self.assertEqual(run(core, width, 0, method), expected)
                for size, index in [(32, 0), (64, 1), (128, 2), (256, 3)]:
                    with self.subTest(core=hex(core), size=size):
                        self.assertEqual(run(core, 1920, size, 0), 0x800000cf | (index << 8))
            for method, expected in [(0x1004, 0x3ffff), (0x1010, 0x120000),
                                     (0x2030, 4), (0x209c, 0), (0, 0)]:
                self.assertEqual(run(0xc37d, 1920, 0, method), expected)
