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
    bool hw_vrr_enabled;
    bool hw_vrr_dirty;
    bool lut_ready;
};
struct nv_rs_kms_device {
    struct { u32 core_channel_class; } caps;
    bool hw_channels_ready;
    void *disp_bar0;
    struct nv_rs_modeset_dma_buf core_pb;
    u32 core_put;
    struct nv_rs_kms_head_state heads[NV_RS_KMS_MAX_HEADS];
};
static void kms_vrr_clear_elv_block_gsp(struct nv_rs_kms_device *d, u32 id);
static void kms_hw_push_vrr_core(struct nv_rs_kms_device *d, u32 hb, bool en, unsigned short hz);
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
static void kms_vrr_clear_elv_block_gsp(struct nv_rs_kms_device *d, u32 id) { (void)d; (void)id; }
static void kms_hw_push_vrr_core(struct nv_rs_kms_device *d, u32 hb, bool en, unsigned short hz) { (void)d; (void)hb; (void)en; (void)hz; }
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
        program = "\n".join((MOCK, defines,
                             function(source, "static u32 nvdisp_cursor_size_code("),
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

    def test_c37d_full_modeset_commit_emits_bounds(self):
        """PRRT_kwDOV-kH5s7E06PR: run the full production kms_hw_commit_head() path
        for a valid C37D modeset and verify all three bounds methods are emitted."""
        source = SOURCE.read_text()
        defines = "\n".join(
            line for line in source.splitlines()
            if line.startswith("#define NVDISP_")
            or line.startswith("#define NV_UDISP_CHANNEL_STRIDE")
        )
        c9_plus_fn = function(source, "static inline bool nvdisp_core_is_c9_plus(")
        kick_fn = function(source, "static void kms_hw_push_core_update(")
        commit_fn = function(source, "static int kms_hw_commit_head(")
        program = f"""
#include <assert.h>
#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;
typedef int32_t s32;
#define __iomem
#define NV_RS_KMS_MAX_HEADS 4U
#define NV_RS_KMS_CONN_DP 1U
#define NV_RS_KMS_CONN_HDMI 2U
#define NV_RS_KMS_CONN_EDP 3U
#define NV_RS_KMS_ELD_MAX_BYTES 96U
#define min_t(type, a, b) ((type)(a) < (type)(b) ? (type)(a) : (type)(b))
#define pr_warn(...) ((void)0)
#define pr_warn_ratelimited(...) ((void)0)
static inline u64 div_u64(u64 a, u32 b) {{ return a / b; }}

{defines}

struct nv_rs_modeset_dma_buf {{ void *cpu_va; }};
struct nv_rs_kms_memory {{
    u64 handle_id; u8 is_vidmem; u8 block_linear;
    u64 vram_offset; u32 rm_ctxdma_handle;
}};
struct nv_rs_kms_mode_timings {{
    u32 pixel_clock_khz, hdisplay, hsync_start, hsync_end, htotal;
    u32 vdisplay, vsync_start, vsync_end, vtotal, flags;
}};
struct nv_rs_dp_dsc_plan {{ u8 dsc_enabled; }};
struct nv_rs_kms_vrr_cleanup {{ bool vrr_pending; bool power_off_pending; u32 head; }};
struct nv_rs_kms_head_state {{
    bool hw_active, hw_modeset_retry, hw_win_owned, hw_win_blanked, hw_disable_pending;
    bool hw_detach_pending, hw_detach_power_off_pending, hw_switch_pending, hw_disable_cleanup_pending, hw_dsc_enabled;
    bool hw_ilut_armed, hw_ilut_dirty, hw_crc_disarm_pending, hw_win_latch_pending, hw_cur_latch_pending;
    bool hw_vrr_enabled, hw_vrr_dirty, lut_ready, color_programmed, hw_win_color_dirty, color_degamma_en;
    bool hw_audio_active, crc_notifier_ready;
    u16 hw_vrr_min_hz;
    u32 hw_dpy_id, hw_sor, hw_sor_proto, hw_pending_cleanup_dpy_mask, lut_ctxdma;
    u32 hw_audio_cleanup_mask, hw_audio_dpy_id, hw_audio_cleanup_dpy_id;
    u8 hw_audio_eld[NV_RS_KMS_ELD_MAX_BYTES], hw_audio_eld_len, hw_audio_max_freq;
    u32 hw_cursor_w, hw_fb_format;
    u32 hw_latch_win_ctx, hw_latch_win_off, hw_latch_win_hi, hw_latch_win_lo, hw_latch_cur_ctx;
    u64 hw_cursor_handle_id, flip_seq;
    struct nv_rs_kms_mode_timings hw_mode;
    struct nv_rs_dp_dsc_plan hw_dsc_plan, pending_dsc_plan;
}};
struct nv_rs_kms_device {{
    u32 gpu_id;
    bool rm_disp_ready, connector_probe_ok, has_physical_connectors, hw_channels_ready;
    bool hw_teardown_unconfirmed, hw_quiescing, pci_removed;
    struct {{ u32 core_channel_class, window_channel_class, cursor_channel_class, max_sors; }} caps;
    void __iomem *disp_bar0;
    struct nv_rs_modeset_dma_buf core_pb, win_pb[NV_RS_KMS_MAX_HEADS];
    u32 core_put, win_put[NV_RS_KMS_MAX_HEADS];
    bool win_ready[NV_RS_KMS_MAX_HEADS], cursor_ready[NV_RS_KMS_MAX_HEADS];
    struct nv_rs_kms_memory *default_lut;
    struct nv_rs_kms_head_state heads[NV_RS_KMS_MAX_HEADS];
}};
struct nv_rs_kms_head_commit {{
    u32 head, dpy_id, connector_type, sor_index;
    u8 enable, tearing, vrr_enabled;
    u16 vrr_min_hz;
    struct nv_rs_kms_mode_timings mode;
    struct nv_rs_kms_memory *primary_mem, *cursor_mem;
    u32 fb_width, fb_height, fb_pitch, fb_format, fb_offset;
    u64 fb_modifier, primary_dma_addr;
    s32 cursor_x, cursor_y;
    u32 cursor_w, cursor_h;
    u8 audio_eld[NV_RS_KMS_ELD_MAX_BYTES], audio_eld_len, audio_max_freq;
}};

static bool readonly_probe = false;
static u32 core_pb_tag = 0U, win_pb_tag = 1U;
static u8 mock_bar0[0x70000];
static u32 core_payload[0x3000 / 4];
static u32 core_written_put[0x3000 / 4];
static u32 core_update_put = 0U;

static bool nvdisp_pb_make_room(void __iomem *c, struct nv_rs_modeset_dma_buf *pb, u32 *put, u32 n) {{
    (void)c; (void)pb; (void)put; (void)n; return true;
}}
static void nvdisp_pb_push1(struct nv_rs_modeset_dma_buf *pb, u32 *put, u32 m, u32 d) {{
    assert((m & 3U) == 0U);
    *put += 8U;
    if (pb->cpu_va == &core_pb_tag) {{
        if ((m / 4U) < (sizeof(core_payload) / sizeof(core_payload[0]))) {{
            core_payload[m / 4U] = d;
            core_written_put[m / 4U] = *put;
        }}
        if (m == NVDISP_CORE_UPDATE)
            core_update_put = *put;
    }}
}}
static void nvdisp_pb_kickoff(void __iomem *c, u32 put) {{ (void)c; (void)put; }}
static bool nvdisp_pb_wait_idle(void __iomem *c, u32 put) {{ (void)c; (void)put; return true; }}
static bool nvdisp_poll_armed_eq(void __iomem *a, u32 m, u32 e) {{ (void)a;(void)m;(void)e; return true; }}
static inline u32 nvdisp_win_present_control(u8 t) {{ (void)t; return 0x00000101U; }}
static void kms_hw_push_win_update(struct nv_rs_kms_device *d, u32 w, u32 pctl, u32 flags) {{ (void)d;(void)w;(void)pctl;(void)flags; }}
static bool kms_uses_fp16_pipe(const struct nv_rs_kms_device *d) {{ (void)d; return false; }}
static bool nvdisp_fourcc_is_fp16(u32 f) {{ (void)f; return false; }}
static bool kms_hw_attach_window_owner(struct nv_rs_kms_device *d, u32 h, void __iomem *cc) {{ (void)d;(void)h;(void)cc; return true; }}
static int kms_hw_disable_head(struct nv_rs_kms_device *d, u32 h, u32 hb, void __iomem *cc, void __iomem *wc) {{ (void)d;(void)h;(void)hb;(void)cc;(void)wc; return 0; }}
static int kms_hw_disable_head_commit(struct nv_rs_kms_device *d, u32 h, u32 hb, void __iomem *cc, void __iomem *wc, bool *os, bool *osa, bool *osca) {{ (void)d;(void)h;(void)hb;(void)cc;(void)wc;(void)os;(void)osa;(void)osca; return 0; }}
static bool kms_hw_quiesce_heads_for_enable(struct nv_rs_kms_device *d, u32 h, u32 dpy) {{ (void)d;(void)h;(void)dpy; return true; }}
static bool kms_hw_blank_window_sync(struct nv_rs_kms_device *d, u32 h, void __iomem *wc, bool w) {{ (void)d;(void)h;(void)wc;(void)w; return true; }}
static bool kms_hw_disarm_crc_sync(struct nv_rs_kms_device *d, u32 h, u32 hb, void __iomem *cc) {{ (void)d;(void)h;(void)hb;(void)cc; return true; }}
static void kms_audio_disable_head(struct nv_rs_kms_device *d, struct nv_rs_kms_head_state *hs, bool p) {{ (void)d;(void)hs;(void)p; }}
static void kms_audio_enable_head(struct nv_rs_kms_device *d, u32 h, struct nv_rs_kms_head_state *hs, const struct nv_rs_kms_head_commit *c) {{ (void)d;(void)h;(void)hs;(void)c; }}
static int kms_validate_mode_locked(struct nv_rs_kms_device *d, u32 dpy, u32 ct, u32 sor, const struct nv_rs_kms_mode_timings *m, u32 fmt) {{ (void)d;(void)dpy;(void)ct;(void)sor;(void)m;(void)fmt; return 0; }}
static bool nvdisp_fourcc_is_10bpc(u32 f) {{ (void)f; return false; }}
static u32 nvdisp_fourcc_to_hw_fmt(u32 c, u32 f) {{ (void)c;(void)f; return 0xcfU; }}
static u32 kms_assign_sor_gsp(struct nv_rs_kms_device *d, u32 dpy, u32 fb) {{ (void)d;(void)dpy; return fb; }}
static u32 kms_query_or_protocol_gsp(struct nv_rs_kms_device *d, u32 dpy, u32 ct, u64 hz) {{ (void)d;(void)dpy;(void)ct;(void)hz; return 1U; }}
static bool kms_train_dp_link_gsp(struct nv_rs_kms_device *d, u32 dpy, u32 sor, u32 h, u32 p, const struct nv_rs_kms_mode_timings *m, u64 hz, bool b10, bool prev, struct nv_rs_dp_dsc_plan *plan) {{ (void)d;(void)dpy;(void)sor;(void)h;(void)p;(void)m;(void)hz;(void)b10;(void)prev;(void)plan; return true; }}
static void kms_enable_hdmi_gsp(struct nv_rs_kms_device *d, u32 dpy, bool on) {{ (void)d;(void)dpy;(void)on; }}
static bool kms_train_hdmi_frl_gsp(struct nv_rs_kms_device *d, u32 dpy, u64 hz) {{ (void)d;(void)dpy;(void)hz; return true; }}
static void kms_hw_push_dsc_core(struct nv_rs_kms_device *d, u32 hb, const struct nv_rs_dp_dsc_plan *p) {{ (void)d;(void)hb;(void)p; }}
static void kms_hw_push_cursor_core(struct nv_rs_kms_device *d, u32 hb, const struct nv_rs_kms_head_commit *c) {{ (void)d;(void)hb;(void)c; }}
static bool kms_hw_cursor_imm_move(struct nv_rs_kms_device *d, u32 h, s32 x, s32 y, bool r) {{ (void)d;(void)h;(void)x;(void)y;(void)r; return true; }}
static int kms_set_monitor_power_gsp(struct nv_rs_kms_device *d, u32 dpy, bool on) {{ (void)d;(void)dpy;(void)on; return 0; }}
static u32 kms_dp_pending_dsc_mask(const struct nv_rs_kms_device *d) {{ (void)d; return 0U; }}
static bool kms_dp_is_disconnected(const struct nv_rs_kms_device *d, u32 dpy) {{ (void)d;(void)dpy; return false; }}
static void kms_dp_clear_disconnected(struct nv_rs_kms_device *d, u32 dpy) {{ (void)d;(void)dpy; }}
static bool kms_dp_has_pending_power_off(const struct nv_rs_kms_device *d, u32 dpy) {{ (void)d;(void)dpy; return false; }}
static void kms_dp_clear_pending_power_off(struct nv_rs_kms_device *d, u32 dpy) {{ (void)d;(void)dpy; }}
static bool kms_dp_teardown_dsc_gsp(struct nv_rs_kms_device *d, u32 dpy) {{ (void)d;(void)dpy; return true; }}
static bool kms_dp_drain_head_pending_mask(struct nv_rs_kms_device *d, struct nv_rs_kms_head_state *hs, u32 s) {{ (void)d;(void)hs;(void)s; return true; }}
static void kms_dp_record_rollback_cleanup(struct nv_rs_kms_device *d, struct nv_rs_kms_head_state *hs, u32 dpy) {{ (void)d;(void)hs;(void)dpy; }}
static void kms_record_cur_latch_locked(const struct nv_rs_kms_device *d, struct nv_rs_kms_head_state *hs, const struct nv_rs_kms_head_commit *c) {{ (void)d;(void)hs;(void)c; }}
#define KMS_VRR_STEP_ALL 3U
static int kms_vrr_drain_dpy_vrr_only(struct nv_rs_kms_device *d, u32 id) {{ (void)d;(void)id; return 0; }}
static bool kms_vrr_has_cleanup_slots_for_commit(struct nv_rs_kms_device *d, u32 o, bool no, u32 i, bool ni) {{ (void)d;(void)o;(void)no;(void)i;(void)ni; return true; }}
static void kms_vrr_clear_elv_block_gsp(struct nv_rs_kms_device *d, u32 id) {{ (void)d;(void)id; }}
static void kms_hw_push_vrr_core(struct nv_rs_kms_device *d, u32 hb, bool en, u16 hz) {{ (void)d;(void)hb;(void)en;(void)hz; }}
static bool kms_hw_detach_head_core(struct nv_rs_kms_device *d, u32 h) {{ (void)d;(void)h; return true; }}
static void kms_dp_mark_dsc_cleanup(struct nv_rs_kms_device *d, u32 s, u32 f, u32 fr) {{ (void)d;(void)s;(void)f;(void)fr; }}
static struct nv_rs_kms_vrr_cleanup *kms_vrr_find_pending_cleanup(struct nv_rs_kms_device *d, u32 id) {{ (void)d;(void)id; return NULL; }}
static u8 kms_vrr_teardown_rm_and_dp_steps(struct nv_rs_kms_device *d, u32 id, u32 p, const struct nv_rs_kms_mode_timings *m, u8 w) {{ (void)d;(void)id;(void)p;(void)m;(void)w; return 0U; }}
static bool kms_vrr_record_pending_cleanup_steps(struct nv_rs_kms_device *d, u32 id, u32 p, const struct nv_rs_kms_mode_timings *m, bool po, u32 h, u8 st) {{ (void)d;(void)id;(void)p;(void)m;(void)po;(void)h;(void)st; return true; }}
static bool kms_vrr_record_pending_cleanup(struct nv_rs_kms_device *d, u32 id, u32 p, const struct nv_rs_kms_mode_timings *m, bool po, u32 h) {{ (void)d;(void)id;(void)p;(void)m;(void)po;(void)h; return true; }}
static bool kms_vrr_drain_slot(struct nv_rs_kms_device *d, struct nv_rs_kms_vrr_cleanup *s, bool a) {{ (void)d;(void)s;(void)a; return true; }}
static int kms_vrr_dpy_head_ownership(const struct nv_rs_kms_device *d, u32 id) {{ (void)d;(void)id; return 0; }}
static bool kms_vrr_record_pending_power_off(struct nv_rs_kms_device *d, u32 id, u32 h) {{ (void)d;(void)id;(void)h; return true; }}
static int kms_vrr_setup_rm_and_dp(struct nv_rs_kms_device *d, u32 id, u32 p, bool dr, bool wa, const struct nv_rs_kms_mode_timings *m, const struct nv_rs_kms_mode_timings *pm, u16 hz, u16 phz, bool *rb) {{ (void)d;(void)id;(void)p;(void)dr;(void)wa;(void)m;(void)pm;(void)hz;(void)phz; if (rb) *rb = false; return 0; }}
static bool kms_head_lut_backed(const struct nv_rs_kms_head_state *hs) {{ (void)hs; return false; }}
static void kms_hw_push_olut_core(struct nv_rs_kms_device *d, u32 hb, const struct nv_rs_kms_head_state *hs) {{ (void)d;(void)hb;(void)hs; }}
static void kms_hw_push_win_color(struct nv_rs_kms_device *d, u32 h, const struct nv_rs_kms_head_state *hs) {{ (void)d;(void)h;(void)hs; }}
static void kms_vrr_cancel_pending_power_off(struct nv_rs_kms_device *d, u32 id) {{ (void)d;(void)id; }}
static void kms_vrr_retry_head_power_off_only(struct nv_rs_kms_device *d, u32 h, u32 skip) {{ (void)d;(void)h;(void)skip; }}
static int kms_hw_apply_vrr_transition(struct nv_rs_kms_device *d, struct nv_rs_kms_head_state *hs, u32 hb, const struct nv_rs_kms_head_commit *c, bool wv, bool cc, bool *os, bool *ot) {{ (void)d;(void)hs;(void)hb;(void)c;(void)wv;(void)cc;(void)os;(void)ot; return 0; }}

{c9_plus_fn}
{kick_fn}
{commit_fn}

int main(void) {{
    struct nv_rs_kms_device dev;
    struct nv_rs_kms_head_commit c;
    struct nv_rs_kms_memory fb = {{ .handle_id = 1ULL, .is_vidmem = 1U, .vram_offset = 0x10000ULL, .rm_ctxdma_handle = 0xfeed0001U }};
    void __iomem *wait_ctrl = NULL;
    u32 wait_put = 0U;

    memset(&dev, 0, sizeof(dev));
    memset(&c, 0, sizeof(c));
    dev.has_physical_connectors = true;
    dev.hw_channels_ready = true;
    dev.caps.core_channel_class = 0xc37dU;
    dev.caps.window_channel_class = 0xc37eU;
    dev.caps.max_sors = 4U;
    dev.disp_bar0 = (void __iomem *)mock_bar0;
    dev.core_pb.cpu_va = &core_pb_tag;
    dev.win_pb[0].cpu_va = &win_pb_tag;
    dev.win_ready[0] = true;

    c.head = 0U; c.enable = 1U; c.dpy_id = 0x1000U; c.connector_type = NV_RS_KMS_CONN_HDMI;
    c.sor_index = 0U; c.fb_format = 8U;
    c.mode.pixel_clock_khz = 148500U;
    c.mode.hdisplay = 1920U; c.mode.hsync_start = 2008U; c.mode.hsync_end = 2052U; c.mode.htotal = 2200U;
    c.mode.vdisplay = 1080U; c.mode.vsync_start = 1084U; c.mode.vsync_end = 1089U; c.mode.vtotal = 1125U;
    c.primary_mem = &fb; c.fb_width = 1920U; c.fb_height = 1080U; c.fb_pitch = 1920U * 4U;

    assert(kms_hw_commit_head(&dev, &c, NULL, NULL, NULL, &wait_ctrl, &wait_put) == 0);
    assert(core_update_put > 0U);
    assert(core_written_put[0x1004U / 4U] > 0U && core_written_put[0x1004U / 4U] < core_update_put);
    assert(core_written_put[0x1010U / 4U] > 0U && core_written_put[0x1010U / 4U] < core_update_put);
    assert(core_written_put[0x2030U / 4U] > 0U && core_written_put[0x2030U / 4U] < core_update_put);
    assert(core_payload[0x1004U / 4U] == 0x3ffffU);
    assert(core_payload[0x1010U / 4U] == 0x120000U);
    assert(core_payload[0x2030U / 4U] == 4U);
    return 0;
}}
"""
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "c37d_bounds_commit"
            subprocess.run(
                ["cc", "-std=gnu11", "-Wall", "-Wextra", "-Werror", "-x", "c", "-", "-o", str(exe)],
                input=program,
                text=True,
                check=True,
            )
            subprocess.run([str(exe)], check=True)
