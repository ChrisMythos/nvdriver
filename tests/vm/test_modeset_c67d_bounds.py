"""Record C57D/C67D/C77D core usage and cursor method payloads without a display device."""

import ctypes
from pathlib import Path
import re
import subprocess
import tempfile
import unittest

SOURCE = Path(__file__).resolve().parents[2] / "kernel-open/nvidia-modeset/nvidia_rs_modeset.c"

MOCK = r"""
#include <stdint.h>
#include <stdbool.h>
typedef uint32_t u32;
typedef uint64_t u64;
struct nv_rs_kms_device { struct { u32 core_channel_class; } caps; u32 core_pb, core_put; };
struct memory { bool is_vidmem; u64 vram_offset; u32 rm_ctxdma_handle; };
struct nv_rs_kms_head_commit { struct memory *cursor_mem; u32 cursor_w; };
static u32 payload[0x3000 / 4];
static bool written[0x3000 / 4];
static void nvdisp_pb_push1(u32 *pb, u32 *put, u32 method, u32 word) {
    (void)pb; (void)put;
    payload[method / 4] = word;
    written[method / 4] = true;
}
"""


def function(source, prefix):
    start = source.index(prefix)
    return source[start:source.index("\n}", start) + 2]


class CoreBoundsTests(unittest.TestCase):
    def test_recorded_method_payloads(self):
        source = SOURCE.read_text()
        defines = "\n".join(line for line in source.splitlines() if line.startswith("#define NVDISP_"))
        cursor = function(source, "static void kms_hw_push_cursor_core(")
        commit = function(source, "static int kms_hw_commit_head(")
        # Keep the actual selection and method calls. Other methods in the commit
        # depend on the display channel and do not affect these payloads.
        calls = re.findall(r"nvdisp_pb_push1\(.*?\);", commit, re.S)
        selected = [call for call in calls if any(method in call for method in (
            "NVDISP_CORE_WIN_FMT_BOUNDS_OFF", "NVDISP_CORE_WIN_USAGE_BOUNDS_OFF",
            "NVDISP_HEAD_SET_USAGE_BOUNDS"))]
        self.assertEqual(len(selected), 3)
        hblank_block = re.search(
            r"if \(is_c67d_plus\) \{\s*nvdisp_pb_push1\([^;]*NVDISP_HEAD_SET_HBLANK_DELAY[^;]*;\s*\}",
            commit,
            re.S,
        )
        self.assertIsNotNone(hblank_block)
        storage_line = re.search(r"storage = \(dev->caps\.window_channel_class[^;]+;", commit)
        self.assertIsNotNone(storage_line)
        selects = "\n".join(line for line in commit.splitlines()
                            if "bool is_c57d_plus =" in line or "bool is_c67d_plus =" in line)
        wrapper = r"""
#include <string.h>
u32 run(unsigned int core, unsigned int width, unsigned int cursor_width, unsigned int method) {
    struct nv_rs_kms_device device = {{core}, 0, 0}, *dev = &device;
    struct { u32 hdisplay; } mode = {width}, *m = &mode;
    struct memory mem = {true, 0x10000, 0x1234};
    struct nv_rs_kms_head_commit commit = {cursor_width ? &mem : 0, cursor_width};
    u32 hbase = 0x2000, win = 0;
    memset(payload, 0, sizeof(payload));
    memset(written, 0, sizeof(written));
    (void)m;
""" + selects + "\n" + "\n".join(selected) + "\n" + hblank_block.group(0) + r"""
    if (method == 0 || method == hbase + NVDISP_HEAD_SET_CTRL_CURSOR) {
        kms_hw_push_cursor_core(dev, hbase, &commit);
        method = hbase + NVDISP_HEAD_SET_CTRL_CURSOR;
    }
    return payload[method / 4];
}
u32 hblank_written(unsigned int core) {
    (void)run(core, 1920, 0, 0x2030);
    return written[(0x2000 + NVDISP_HEAD_SET_HBLANK_DELAY) / 4] ? 1U : 0U;
}
u32 pitch_storage(unsigned int win_class) {
    struct { struct { u32 window_channel_class; } caps; } device = {{win_class}}, *dev = &device;
    u32 storage = 0xffU;
    """ + storage_line.group(0) + r"""
    return storage;
}
"""
        c9_plus = function(source, "static inline bool nvdisp_core_is_c9_plus(")
        disabled = "static u32 nvdisp_cursor_ctrl_disabled("
        program = "\n".join((MOCK, defines, c9_plus, function(source, "static u32 nvdisp_cursor_size_code("),
                             function(source, disabled) if disabled in source else "", cursor, wrapper))
        with tempfile.TemporaryDirectory() as tmp:
            lib = Path(tmp) / "record.so"
            subprocess.run(["cc", "-shared", "-fPIC", "-Wall", "-Werror", "-x", "c",
                            "-", "-o", lib], input=program, text=True, check=True)
            cdll = ctypes.CDLL(str(lib))
            run = cdll.run
            run.argtypes = [ctypes.c_uint32] * 4
            run.restype = ctypes.c_uint32
            hblank_written = cdll.hblank_written
            hblank_written.argtypes = [ctypes.c_uint32]
            hblank_written.restype = ctypes.c_uint32
            pitch_storage = cdll.pitch_storage
            pitch_storage.argtypes = [ctypes.c_uint32]
            pitch_storage.restype = ctypes.c_uint32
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

            # Runtime verification: C57D does NOT emit C67D+ HBLANK_DELAY (0x2364);
            # C67D/C77D DO emit it; C57E uses pitch storage 0x10 while C67E+ uses 0x00.
            self.assertEqual(hblank_written(0xc37d), 0)
            self.assertEqual(hblank_written(0xc57d), 0)
            self.assertEqual(hblank_written(0xc67d), 1)
            self.assertEqual(hblank_written(0xc77d), 1)
            self.assertEqual(pitch_storage(0xc37e), 0x10)
            self.assertEqual(pitch_storage(0xc57e), 0x10)
            self.assertEqual(pitch_storage(0xc67e), 0x00)
            self.assertEqual(pitch_storage(0xc77e), 0x00)

    def test_turing_c57x_detach_runtime_behavior(self):
        """Exercise real kms_hw_blank_window_sync + kms_hw_detach_head_core with stateful non-zero readl."""
        source = SOURCE.read_text()
        defines = "\n".join(line for line in source.splitlines() if line.startswith("#define NVDISP_"))
        c9_plus_fn = function(source, "static inline bool nvdisp_core_is_c9_plus(")
        poll_fn = function(source, "static bool nvdisp_poll_armed_eq(")
        iso0_fn = function(source, "static void kms_hw_push_window_iso0(")
        kick_fn = function(source, "static void kms_hw_kick_window_update(")
        blank_fn = function(source, "static bool kms_hw_blank_window_sync(")
        detach_fn = function(source, "static bool kms_hw_detach_head_core(struct nv_rs_kms_device *dev, u32 head)\n{")
        cursor_disabled_fn = function(source, "static u32 nvdisp_cursor_ctrl_disabled(")
        cursor_size_fn = function(source, "static u32 nvdisp_cursor_size_code(")
        cursor_fn = function(source, "static void kms_hw_push_cursor_core(")

        harness = f"""
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
typedef uint32_t u32;
typedef uint64_t u64;
#define __iomem
#define pr_warn_ratelimited(...) ((void)0)
#define NV_RS_KMS_MAX_HEADS 4U
#define NV_UDISP_CHANNEL_STRIDE 0x1000U
{defines}
struct nv_rs_kms_memory {{ bool is_vidmem; u64 vram_offset; u32 rm_ctxdma_handle; }};
struct nv_rs_modeset_dma_buf {{ void *cpu_va; }};
struct nv_rs_kms_head_state {{
    bool hw_active;
    bool hw_scanout_armed;
    bool hw_win_blanked;
    u32  hw_sor;
    u32  hw_sor_proto;
    bool hw_sor_claimed;
    bool crc_notifier_ready;
}};
struct nv_rs_kms_device {{
    bool hw_channels_ready;
    struct {{ u32 core_channel_class; u32 window_channel_class; u32 max_sors; }} caps;
    void __iomem *disp_bar0;
    struct nv_rs_modeset_dma_buf core_pb;
    u32 core_put;
    struct nv_rs_modeset_dma_buf win_pb[NV_RS_KMS_MAX_HEADS];
    u32 win_put[NV_RS_KMS_MAX_HEADS];
    bool win_ready[NV_RS_KMS_MAX_HEADS];
    struct nv_rs_kms_head_state heads[NV_RS_KMS_MAX_HEADS];
}};
struct nv_rs_kms_head_commit {{ struct nv_rs_kms_memory *cursor_mem; u32 cursor_w; }};

static u32 mock_bar0_dummy[0x20000 / 4];
static u32 mock_armed_reads_before_zero = 0U;
static u32 mock_armed_read_count = 0U;
static bool mock_armed_stuck = false;
static u32 core_push_count = 0U;
static bool saw_win_kick = false;
static u32 win_kicked_put = 0U;
static bool saw_win_idle_ok = false;
static bool saw_core_kick = false;
static u32 core_kicked_put = 0U;
static bool saw_owner_none_write = false;
static bool saw_core_before_armed_zero = false;
static bool saw_sor_write = false;
static u32 last_sor_val = 0xffffffffU;

static u32 readl(const void *p) {{
    uintptr_t off = (uintptr_t)p - (uintptr_t)mock_bar0_dummy;
    if (off == NVDISP_WIN_ARMED_BAR0_BASE + NVDISP_WIN_SET_CTX_DMA_ISO0) {{
        if (!saw_win_idle_ok)
            return 0xc0ffee01U;
        mock_armed_read_count++;
        if (mock_armed_stuck)
            return 0x12345678U;
        if (mock_armed_read_count <= mock_armed_reads_before_zero)
            return 0xc0ffee01U;
        return 0U;
    }}
    return 0U;
}}
static void usleep_range(unsigned int a, unsigned int b) {{ (void)a; (void)b; }}
static bool nvdisp_pb_make_room(void *c, struct nv_rs_modeset_dma_buf *pb, u32 *put, u32 n) {{
    (void)c; (void)pb; (void)put; (void)n; return true;
}}
static void nvdisp_pb_push1(struct nv_rs_modeset_dma_buf *pb, u32 *put, u32 m, u32 d) {{
    *put += 8U;
    if (pb->cpu_va == (void *)0x1000) {{
        core_push_count++;
        if (!saw_win_idle_ok || mock_armed_read_count <= mock_armed_reads_before_zero)
            saw_core_before_armed_zero = true;
        if (m == NVDISP_CORE_WIN_SET_CTRL_BASE)
            saw_owner_none_write = true;
        if (m == NVDISP_CORE_SOR_SET_CTRL_BASE + 1U * 0x20U) {{
            saw_sor_write = true;
            last_sor_val = d;
        }}
    }}
}}
static void nvdisp_pb_kickoff(void *c, u32 put) {{
    uintptr_t off = (uintptr_t)c - (uintptr_t)mock_bar0_dummy;
    if (off == 0x10000U) {{
        saw_win_kick = true;
        win_kicked_put = put;
    }} else if (off == 0U) {{
        saw_core_kick = true;
        core_kicked_put = put;
    }}
}}
static bool nvdisp_pb_wait_idle(void *c, u32 put) {{
    uintptr_t off = (uintptr_t)c - (uintptr_t)mock_bar0_dummy;
    if (off == 0x10000U) {{
        if (!saw_win_kick || put == 0U || put != win_kicked_put)
            return false;
        saw_win_idle_ok = true;
        return true;
    }}
    if (off == 0U)
        return saw_core_kick && put != 0U && put == core_kicked_put;
    return false;
}}

{c9_plus_fn}
{poll_fn}
{cursor_size_fn}
{cursor_disabled_fn}
{cursor_fn}
{iso0_fn}
{kick_fn}
{blank_fn}
{detach_fn}

int main(void) {{
    struct nv_rs_kms_device dev;
    memset(&dev, 0, sizeof(dev));
    dev.hw_channels_ready = true;
    dev.caps.core_channel_class = 0xc57dU;
    dev.caps.window_channel_class = 0xc57eU;
    dev.caps.max_sors = 4U;
    dev.disp_bar0 = (void __iomem *)mock_bar0_dummy;
    dev.core_pb.cpu_va = (void *)0x1000;
    dev.win_pb[0].cpu_va = (void *)0x2000;
    dev.win_ready[0] = true;

    /* 1. Non-zero ARMED ISO0 transitions to 0 on 4th poll after Window kickoff + idle ->
     * Window blanks before Core, no OWNER_NONE (WIN_SET_CTRL) emitted, SOR cleared cleanly. */
    dev.heads[0].hw_active = true;
    dev.heads[0].hw_scanout_armed = true;
    dev.heads[0].hw_sor = 1U;
    dev.heads[0].hw_sor_proto = 8U;
    dev.heads[0].hw_sor_claimed = true;
    mock_armed_reads_before_zero = 3U;
    mock_armed_read_count = 0U;
    mock_armed_stuck = false;
    saw_win_kick = false;
    win_kicked_put = 0U;
    saw_win_idle_ok = false;
    saw_core_kick = false;
    core_kicked_put = 0U;
    assert(kms_hw_detach_head_core(&dev, 0U));
    assert(saw_win_kick && saw_win_idle_ok && win_kicked_put == dev.win_put[0]);
    assert(saw_core_kick && core_kicked_put == dev.core_put);
    assert(mock_armed_read_count == 4U);
    assert(!saw_core_before_armed_zero);
    assert(!saw_owner_none_write);
    assert(saw_sor_write && last_sor_val == 0U);
    assert(!dev.heads[0].hw_sor_claimed && !dev.heads[0].hw_scanout_armed);

    /* 2. Stuck non-zero ARMED ISO0 fails a real Window blank attempt and aborts before ANY Core push. */
    dev.win_put[0] = 0U;
    dev.core_put = 0U;
    dev.heads[0].hw_active = true;
    dev.heads[0].hw_scanout_armed = true;
    dev.heads[0].hw_win_blanked = false;
    dev.heads[0].hw_sor = 1U;
    dev.heads[0].hw_sor_claimed = true;
    core_push_count = 0U;
    saw_win_kick = false;
    win_kicked_put = 0U;
    saw_win_idle_ok = false;
    saw_core_kick = false;
    core_kicked_put = 0U;
    mock_armed_read_count = 0U;
    mock_armed_stuck = true;
    assert(!kms_hw_detach_head_core(&dev, 0U));
    assert(saw_win_kick && saw_win_idle_ok && win_kicked_put == dev.win_put[0]);
    assert(!dev.heads[0].hw_win_blanked);
    assert(core_push_count == 0U && !saw_core_kick);
    assert(mock_armed_read_count >= 200U);
    return 0;
}}
"""
        with tempfile.TemporaryDirectory() as tmp:
            probe = Path(tmp) / "c57x_detach_probe"
            subprocess.run(["cc", "-std=c11", "-Wall", "-Werror", "-x", "c", "-", "-o", probe],
                           input=harness, text=True, check=True)
            subprocess.run([probe], cwd=tmp, check=True, timeout=15)
